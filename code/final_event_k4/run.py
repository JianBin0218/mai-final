"""Train matched internal writers and score the final source-disjoint event mixtures."""
import csv
import hashlib
import json
import os
import random
import sys
import time
from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import DynamicCache

modules = Path("transfer_dev_1202")
sys.path.insert(0, str(modules.resolve() if modules.is_dir() else Path(__file__).resolve().parents[1]))
from b2_mixtures import Backbone, SUFFIX
from b3_latent import Writer

ROOT = Path("final_event_k4")
SEED = int(os.environ.get("EVENT_WRITER_SEED", "17"))
OUT = ROOT if SEED == 17 else ROOT / f"seed-{SEED}"
ARMS = ("question_choices", "question", "audio_only")

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def tensor_id(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

def save(obj, p):
    tmp = p.with_suffix(".part")
    torch.save(obj, tmp)
    tmp.replace(p)

class Experiment:
    def __init__(self):
        self.m = Backbone(ROOT/"cache/features")
        self.w = Writer(self.m, 4)
        self.device = self.m.embed.weight.device
        self.dtype = self.m.embed.weight.dtype
        self.head = self.m.lm.lm_head.weight[self.m.ids].detach().contiguous()
        assert not any(p.requires_grad for p in self.m.base.parameters())

    @lru_cache(None)
    def audio(self, path):
        return self.m.features(path).detach().to(self.dtype)

    @lru_cache(None)
    def template(self, text, with_audio=True):
        if with_audio:
            tokens, i = self.w.template(text)
            emb = self.m.embed(tokens)[0]
            return emb[:i], emb[i+1:]
        msg = [dict(role="user", content=[dict(type="text", text=text)])]
        s = self.m.proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        return self.m.embed(self.m.proc.tokenizer(s, return_tensors="pt").input_ids.cuda())[0]

    @lru_cache(None)
    @torch.no_grad()
    def prefix(self, path):
        prefix, _ = self.template(None)
        emb = torch.cat((prefix, self.audio(path)))[None]
        kv = self.m.lm.model(inputs_embeds=emb, use_cache=True).past_key_values
        return [(k.detach().cpu(), v.detach().cpu()) for k,v in kv.to_legacy_cache()]

    def write(self, path, texts):
        # Exactly the B3 writer with a frozen causal prefix; no query or options enter the prefix.
        suffixes = []
        prefix, _ = self.template(None)
        for text in texts:
            pref, tail = self.template(text)
            assert torch.equal(pref, prefix)
            suffixes.append(torch.cat((tail, self.w.tokens.to(self.dtype))))
        b = len(texts)
        kv = DynamicCache.from_legacy_cache(tuple((k.cuda().expand(b,-1,-1,-1), v.cuda().expand(b,-1,-1,-1))
                                                  for k,v in self.prefix(path)))
        output = self.m.lm.model(inputs_embeds=pad_sequence(suffixes, batch_first=True),
                                 past_key_values=kv, use_cache=True).last_hidden_state
        return torch.stack([output[i, len(s)-4:len(s)].float() for i,s in enumerate(suffixes)]) * self.w.scale + self.w.bias

    def read(self, latents, texts):
        sequences = []
        for z, text in zip(latents, texts):
            if z is None:
                sequences.append(self.template(text, False))
            else:
                prefix, tail = self.template(text)
                sequences.append(torch.cat((prefix, z.to(self.dtype), tail)))
        # Right padding occurs strictly after each reported causal output.
        h = self.m.lm.model(inputs_embeds=pad_sequence(sequences,batch_first=True), use_cache=False).last_hidden_state
        h = torch.stack([h[i,len(s)-1] for i,s in enumerate(sequences)])
        return F.linear(h, self.head).float()

def make_schedule(clips):
    rng = random.Random(SEED)
    layouts = [[rng.randrange(2) for _ in c["questions"]] for c in clips]
    schedule = []
    for e in range(2):
        order = list(range(len(clips)))
        rng.shuffle(order)
        for i in order:
            schedule.append((i,[bit ^ e for bit in layouts[i]]))
    return schedule

def train(x, clips, arm, schedule, initial, *, writer_indices=None, output_dir=OUT):
    x.w.load_state_dict(initial)
    opt = torch.optim.AdamW(x.w.parameters(), lr=0.001, weight_decay=0)
    loss_log = []
    begin = time.monotonic()
    for step,(i,orders) in enumerate(schedule,1):
        c = clips[i]
        qs = c["questions"]
        stems = [q["stem"] for q in qs]
        texts = [s + SUFFIX[o] for s,o in zip(stems,orders)]
        writer_texts = {ARMS[0]:texts, ARMS[1]:stems, ARMS[2]:[None]}[arm]
        if writer_indices is not None:
            writer_texts = [writer_texts[j] for j in writer_indices[step-1]]
        z = x.write(c["path"], writer_texts)
        logits = x.read(z.expand(4,-1,-1), texts)
        target = torch.tensor([o if q["yes"] else 1-o for q,o in zip(qs,orders)],device="cuda")
        loss = F.cross_entropy(logits, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(x.w.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        loss_log.append(float(loss.detach()))
        if step % 48 == 0:
            print(arm,step,len(schedule),"loss",round(sum(loss_log[-48:])/48,3), "seconds",round(time.monotonic()-begin),flush=True)
    save(x.w.state_dict(), output_dir/f"{arm}.pt")
    return dict(steps=len(schedule),loss_by_48=[sum(loss_log[i:i+48])/48 for i in range(0,len(loss_log),48)],
                checkpoint_sha256=sha(output_dir/f"{arm}.pt"))

@torch.no_grad()
def evaluate(x, clips, arm):
    rows = []
    calls = 0
    for clip in clips:
        path = clip["path"]
        qs = clip["questions"]
        stems = [q["stem"] for q in qs]
        prompts = [s+SUFFIX[o] for o in (0,1) for s in stems]
        if arm == "audio_only":
            unique = list(x.write(path,[None]).unbind())
            zs = unique * 8
        elif arm == "question":
            unique = list(x.write(path,stems).unbind())
            zs = unique * 2
        elif arm == "question_choices":
            unique = [v for start in (0,4) for v in x.write(path,prompts[start:start+4]).unbind()]
            zs = unique
        else:
            unique = []
            zs = [x.audio(path) if arm == "full_audio" else None]*8
        calls += len(unique)
        conditions = [("matched",zs)]
        if arm == "question_choices":
            conditions.append(("crossed",zs[4:]+zs[:4]))
        for layout, values in conditions:
            logits = torch.cat([x.read(values[i:i+4],prompts[i:i+4]) for i in (0,4)])
            assert logits.shape == (8,2) and torch.isfinite(logits).all()
            for j,(v, scores) in enumerate(zip(values,logits.tolist())):
                q = qs[j%4]
                order = j//4
                key = tensor_id(v) if unique else ""
                rows.append(dict(arm=arm, condition=layout, group=clip["group"], path=path, slots="".join(map(str,clip["slots"])),
                    event=q["idx"], category=q["category"], yes=int(q["yes"]), order=order, predicted_yes=int((scores[1]>scores[0])==bool(order)),
                    logit_A=scores[0],logit_B=scores[1],latent_hash=key))
    if arm in ARMS:
        assert calls == len(clips)*{"audio_only":1,"question":4,"question_choices":8}[arm]
    dst = OUT/f"scores-{arm}.csv"
    with dst.with_suffix(".part").open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    dst.with_suffix(".part").replace(dst)
    return dict(recordings=len(clips), unique_writer_outputs_computed=calls, rows=len(rows))

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    data = json.loads((ROOT/"clips.json").read_text())
    train_clips, test = data["train"], data["test"]
    schedule = make_schedule(train_clips)
    x = Experiment()
    # Common scale calibration from training audio only. Check accelerated writer and reader against
    # the project's native entry points before the first optimizer update.
    with torch.no_grad():
        sample = train_clips[0]
        p = sample["path"]
        stem = sample["questions"][0]["stem"]
        z = x.write(p,[None,stem])[1]
        ref = x.w(x.audio(p), stem)
        rel = float((z-ref).norm()/ref.norm())
        text = stem+SUFFIX[0]
        pred = x.read([z],[text])[0]
        pred_ref = x.m.decode(z,text)
        diff = float((pred-pred_ref).abs().max())
        print("native equivalence", rel, diff,flush=True)
        assert rel < .04 and diff < .25, (rel,diff)
        probes = train_clips[::12]
        h = torch.cat([x.write(c["path"],[None])[0] for c in probes])
        a = torch.cat([x.audio(c["path"]).float() for c in probes])
        x.w.scale.copy_(a.square().mean(0).sqrt()/h.square().mean(0).sqrt().clamp_min(1e-6))
    initial = {k:v.detach().clone() for k,v in x.w.state_dict().items()}
    meta = dict(seed=SEED, k=4, trainable_parameters=sum(p.numel() for p in x.w.parameters()),
        writer_reference_rel_error=rel, reader_reference_max_logit_error=diff, protocol_sha256=sha(ROOT/"protocol.txt"),
        clips_sha256=sha(ROOT/"clips.json"), schedule_sha256=hashlib.sha256(json.dumps(schedule).encode()).hexdigest(),
        gpu=torch.cuda.get_device_name(),gpu_index=os.environ["CUDA_VISIBLE_DEVICES"], model_revision=json.loads((Path(os.environ.get("MAI_MODEL_DIR", "model"))/"manifest.json").read_text())["sha"],
        train={},evaluation={})
    prior = json.loads((OUT/"run.json").read_text()) if (OUT/"run.json").exists() else {}
    if prior:
        for field in ("protocol_sha256", "clips_sha256", "schedule_sha256", "model_revision"):
            if prior.get(field) != meta[field]:
                raise ValueError(f"existing run has different {field}")
        meta["train"].update(prior["train"])
    for arm in ARMS:
        checkpoint=OUT/f"{arm}.pt"
        if arm in meta["train"] and checkpoint.exists():
            assert sha(checkpoint)==meta["train"][arm]["checkpoint_sha256"]
        else:
            # An interrupted save can leave a checkpoint without its metadata.
            # Rebuild that arm from the same initial state and deterministic schedule.
            meta["train"][arm]=train(x,train_clips,arm,schedule,initial)
        temp=OUT/"run.part"
        temp.write_text(json.dumps(meta,indent=2))
        temp.replace(OUT/"run.json")
    for arm in (*ARMS,"full_audio","text_only"):
        if arm in ARMS:
            x.w.load_state_dict(torch.load(OUT/f"{arm}.pt",weights_only=True))
        meta["evaluation"][arm]=evaluate(x,test,arm)
        print("evaluated",arm,meta["evaluation"][arm],flush=True)
    meta["peak_allocated_gib"]=torch.cuda.max_memory_allocated()/2**30
    (OUT/"run.part").write_text(json.dumps(meta,indent=2))
    (OUT/"run.part").replace(OUT/"run.json")

if __name__=="__main__":
    main()
