"""Synchronized single-question reads from CPU-resident bytes on development clips."""
import hashlib
import random
import sys
import time
import numpy as np
import torch
from worker import A, check_guard, load_model
from four import BUILD, setup, coefficients, question_embeddings, examples
from reader import checkpoints, prompts
from memory import unpack
from positions import uniform
from position_decoder import unpack_coefficients, summarize, direct_read, rewrite
from mechanism import restore
from sources import read, save, sha

from read_fixed import one as static_answer
from fixed import encode
from write_fixed import writer
from acoustic import state as load_transform
from selection import identify

RNG = 2026121518


def score_question(x, packet, bank, net, question, prompt):
    """The question-conditioned control. Its arguments include a single text and one option order."""
    z = coefficients(torch.from_numpy(packet)[None], bank)
    cue = question_embeddings(x,[question])
    slots = net(z,cue)[0]
    assert slots.shape == (4,len(bank["center"]))
    return direct_read(x, slots, [x.template(prompt)[1]], uniform(z.size(1),4), True)[0]


@torch.no_grad()
def run(x, model, name, epoch, bank, text):
    root = BUILD/model
    qs,_ = examples("dev")
    path = root/"dev.npy"
    assert read(root/"packets.json")["dev"]["sha256"]==sha(path)
    records = np.load(path,allow_pickle=False)
    t = int(records[0,-2])+256*int(records[0,-1])
    net, key = restore(model,name,epoch,bank,text,t)
    prior = checkpoints(model,[17],device=x.device)
    old = read(A/"position_lock.json")[model]
    policy = old["policy"]
    arms = ["matched_read", "full", old["winner"], "optimal_time_4", "current", "fixed"]
    folder = root/name/"blind"/f"files{epoch:02}"
    meta = read(folder/"dev.json")
    path = folder/"dev-fixed.bin"
    assert sha(path)==meta["outputs"]["fixed"]["sha"]
    frozen = np.fromfile(path,dtype=np.uint8).reshape(records.shape)
    shared = load_transform(model,"cpu")
    params,ckpt = writer(model,name,epoch,shared)
    assert ckpt==meta["checkpoint"]
    write_times = []
    changed_write = 0
    rng = random.Random(RNG)
    counts = []
    stamp = time.perf_counter()

    def one(arm, r, cue, prompt, earlier, saved, layout):
        if arm == "fixed":
            return static_answer(x,model,saved,cue,layout)
        if arm == "matched_read":
            value = torch.from_numpy(earlier).view(torch.bfloat16).to(x.device)
            return x.read([value],[prompt])[0]
        if arm == "current":
            return score_question(x,r,bank,net,cue,prompt)
        data = torch.from_numpy(r).to(x.device)
        if arm == "full":
            audio = unpack(data,bank)
            edges, timed = list(range(len(audio)+1)),False
        else:
            coeff = unpack_coefficients(data,bank)
            _,audio,edges,timed = next(summarize(coeff,bank,[arm]))
        if policy=="direct":
            return direct_read(x,audio,[x.template(prompt)[1]],edges,timed)[0]
        h = rewrite(x,audio,[cue],prior,edges,timed)
        return x.read([h[0,0]],[prompt])[0]

    for i,(r,stem) in enumerate(zip(records, qs, strict=True)):
        u = i%4
        q, layout = u^2, (i//4)%2
        cue = stem[q]
        prompt = prompts([cue])[layout]
        for s in (None,stem[u],cue,prompt):
            x.template(s)
        # Supply an actual four-vector BF16 memory. Its offline construction is excluded from read cost.
        original = torch.load(A.parent/"cache/reuse/features"/model/"dev"/(str(i)+".pt"),
                              weights_only=True,map_location=x.device)
        state = rewrite(x,original,[stem[u]],prior,list(range(len(original)+1)),False)
        earlier = state[0,0].bfloat16().contiguous().view(torch.uint8).cpu().numpy().copy()
        assert earlier.nbytes==r.nbytes
        del state,original
        saved = frozen[i]
        entry = torch.from_numpy(r)[None]
        if i < 4:
            encode(model,entry,shared,params)
        start = time.perf_counter_ns()
        on_cpu,_ = encode(model,entry,shared,params)
        write_times.append((time.perf_counter_ns()-start)*1.e-6)
        changed_write += int(np.any(on_cpu.numpy()[0]!=saved))
        if i < 4:
            for arm in arms:
                one(arm,r,cue,prompt,earlier,saved,layout)
        order = arms.copy()
        rng.shuffle(order)
        elapsed, scores, memory = {}, {}, {}
        for arm in order:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            begin = time.perf_counter_ns()
            out = one(arm,r,cue,prompt,earlier,saved,layout)
            torch.cuda.synchronize()
            elapsed[arm] = (time.perf_counter_ns()-begin)*1.e-6
            memory[arm] = torch.cuda.max_memory_allocated()-before
            assert out.shape==(2,) and out.isfinite().all()
            scores[arm] = out.tolist()
        counts.append(dict(index=i,q=q,decision_order=layout,packet=hashlib.sha256(r.tobytes()).hexdigest(),
                           ms=elapsed,sequence=order,peak_increment=memory,scores=scores))
        if (i+1)%32==0:
            print(model, "timing", i+1, round(time.perf_counter()-stamp,2), flush=True)
    summary = {k: np.percentile([r["ms"][k] for r in counts], [25,50,75]).tolist() for k in arms}
    print(model,"milliseconds",summary,flush=True)
    d = records.shape[1]//8
    rank = net.rms.numel()
    macs = d*64 + t*rank*64 + 4*64*t + 4*t*rank + 4*rank*d
    proof = dict(model=model,job=name,epoch=epoch,checkpoint=key,arms=arms,policy=policy,
                 device=torch.cuda.get_device_name(),torch=str(torch.__version__),seed=RNG,
                 quartiles=summary,measurements=counts,conversions_ms=write_times,
                 fixed_checkpoint=ckpt,file=sha(path),single_write_changed=changed_write,
                 conversion_quartiles=np.percentile(write_times,[25,50,75]).tolist(),parameters=sum(p.numel() for p in net.parameters()),
                 frame_positions=t,rank=rank,decoder_positions=4,bytes=8*d,selector_matrix_macs=macs)
    save(root/name/f"timing{epoch:02}.json",proof)


if __name__=="__main__":
    check_guard()
    m, = sys.argv[1:]
    name,epoch,_ = identify(m,17,"fixed")
    x = load_model(m)
    bank, _, text = setup(x,m)
    run(x,m,name,int(epoch),bank,text)
