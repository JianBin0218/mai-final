"""Score the locked post-review fits. Ingest and read run in separate processes.

Files are concatenations for efficient evaluation. Each offset addresses one
independently serialized 8D-byte file. A language-model writer sees only its
own first stem. The reading process uses a single current prompt per sequence.
"""
from pathlib import Path
import os
import sys
import time
import numpy as np
import torch

from worker import check_guard,load_model
from review_lock import (HERE,K,NAT,OUT,Q,SEEDS,OLD_FITS,LAB_FITS,FAMILIES,ORDER,verify,role_path,
                         family,manifest,wall,sample,archive,read,sha,get_scores,freeze,variant,
                         EQUAL,selected,check_human,check_scores,roles,tags,name)
from cohorts import write_scores,digest
from fixed import D,T,encode,decode
from four import Direct,Four,question_embeddings,encode_stems,examples,no_reread,coefficients
from reader import prefix,write_states,native,prompts
from acoustic import state
from memory import write_record
from codec import arrays
from read_fixed import score
from full_width import FullWidthWriter
from measures import OTHER

LANG=("matched","equal","selected","reference")
LINEAR=("fixed","wide","lab")


def info_file(m,split):
    return OUT/f"{m}-{split}-files.json"


def binary(m,split,tag):
    return wall(m,split)/"files"/(tag+".bin")


def packets(m,split,proof):
    rows=manifest(split)
    n=len(rows)
    expected={name(a,s) for a,s in tags(m,split)}
    assert set(proof["files"])==expected
    for tag,meta in proof["files"].items():
        path=binary(m,split,tag)
        per=1 if tag.split("-")[0] in LINEAR else 4
        assert path.stat().st_size==meta["size"]==8*D[m]*n*per and sha(path)==meta["sha"]


def store_bytes(path,buf):
    if path.is_file():
        assert sha(path)==digest(buf)
    else:
        path.parent.mkdir(exist_ok=True,parents=True)
        tmp=path.with_suffix(".part")
        tmp.write_bytes(buf)
        tmp.replace(path)
    return dict(sha=sha(path),size=path.stat().st_size)


def pack(z,d):
    assert z.shape[-2:]==(4,d) and torch.isfinite(z).all() and sys.byteorder=="little"
    return z.to(dtype=torch.bfloat16,device="cpu").contiguous().view(torch.uint8).reshape(-1,8*d).numpy()


def language_parameters(m,role,device):
    states=[]
    for seed in ORDER.get(role,SEEDS):
        p=role_path(m,role,seed)
        if role=="matched":
            values=torch.load(p,map_location=device,weights_only=True)
        else:
            values={k:a.to(device) for k,a in arrays(p).items() if k!="dev"}
        assert set(values)=={"scale","bias","tokens"}
        states.append(values)
    return states


def current_selector(x,m,weights,q4,vocab,stems,bank):
    training=sorted({s for row in examples("train")[0] for s in row})
    assert set(vocab)<=set(training)
    text=question_embeddings(x,training)
    net=Four(bank,text,T[m],blind=False,locality=4.).to(x.device)
    assert set(weights)==set(dict(net.named_parameters()))
    for key,t in net.named_parameters():
        t.copy_(weights[key].to(x.device))
    net.eval().requires_grad_(False)
    ids=encode_stems(training,stems,x.device)
    results=[]
    for i in range(0,len(q4),8):
        z=coefficients(q4[i:i+8],bank)
        # One four-vector record for each of the four independent writing stems.
        h=net(z.repeat_interleave(4,0),text[ids[i*4:(i+8)*4]])
        results.append(pack(h,D[m]))
    return np.concatenate(results)


def fit_files(x,m,split,rows,proof,packets4):
    from write_fixed import records
    stems=[r["stems"] for r in rows]
    vocab=sorted({t for qs in stems for t in qs})
    if split=="discovery":
        q4=records(m,"fresh")
        # These are the bytes used to evaluate the archived two-epoch Cued.
        orig=read(Q/f"{m}-fresh.json")
        assert digest(q4)==orig["packet_id"]
    else:
        q4=packets4
    assert q4.shape==(len(rows),8*D[m]) and q4.dtype==np.uint8
    proof["frame_file"]=digest(q4)
    q4=torch.from_numpy(q4)
    bank=state(m,x.device)
    cpu=state(m,"cpu")
    for role,s in tags(m,split):
        if role in LANG:
            continue
        tag=name(role,s)
        weights=arrays(role_path(m,role,s))
        if role=="fixed":
            value=torch.cat([encode(m,b,cpu,weights)[0] for b in q4.split(32)]).numpy()
        else:
            assert role in ("cued","tuned")
            value=current_selector(x,m,weights,q4,vocab,stems,bank)
        proof["files"][tag]=store_bytes(binary(m,split,tag),value.tobytes())
        print(m,split,"stored",tag,flush=True)


def raw_original(m,index,row,meta):
    p=HERE/"build/natural"/m/"test/encoder"/(row["key"]+".bf16")
    assert sha(p)==meta["features"][index]
    a=torch.frombuffer(bytearray(p.read_bytes()),dtype=torch.bfloat16).view(-1,D[m])
    assert len(a)==meta["frames"][index]
    return a


@torch.no_grad()
def ingest(x,m,split,lock):
    start=time.monotonic()
    rows=manifest(split)
    dest=info_file(m,split)
    if dest.is_file():
        info=read(dest)
        assert info["lock"]==lock
        packets(m,split,info)
        return
    controlled=family(split)=="controlled"
    proof=dict(model=m,split=split,lock=lock,files={},acoustic=[],devices=[],parts=[])
    configs={a:language_parameters(m,a,x.device) for a in roles(m,split) if a in LANG}
    pooled={name(a,s):FullWidthWriter(m,arrays(role_path(m,a,s)))
            for a,s in tags(m,split) if a in ("lab","wide")}
    frozen=read(NAT/f"{m}-test-ingest.json") if split=="original" else None
    bank=state(m,x.device) if controlled else None
    dest_dir=wall(m,split)/"ingestion"
    dest_dir.mkdir(parents=True,exist_ok=True)
    for i,c in enumerate(rows):
        p=dest_dir/f"{i:04d}.npz"
        record=dict(lock=lock,index=i,split=split,model=m)
        if p.with_suffix(".json").exists():
            values,metadata=get_scores(p)
            assert metadata["input"]==record
        else:
            if split=="original":
                frames=raw_original(m,i,c,frozen)
            else:
                assert sha(Path(c["path"]))==c["wave"]
                frames=x.audio(c["path"]).cpu().contiguous()
                x.audio.cache_clear()
            assert frames.dtype==torch.bfloat16 and frames.size(1)==D[m] and torch.isfinite(frames).all()
            if frozen is not None:
                assert digest(frames.contiguous().view(torch.uint8).numpy())==frozen["features"][i]
            if controlled:
                assert frames.size(0)==T[m]
            raw=frames.to(x.device)
            # All question-independent writes precede the reference writers.
            values={key:np.frombuffer(writer.ingest(frames),dtype=np.uint8) for key,writer in pooled.items()}
            if split=="confirmation":
                values["q4"]=write_record(raw,bank).cpu().numpy().copy()
            if split=="stress":
                for field,a in (("native",raw),("text",None)):
                    # Match crowd_score.direct, including its batch sizes.
                    z=native(x,[a]*8,prompts(c["stems"]),2 if a is not None else 8)
                    values[field]=z.view(4,2,2).float().cpu().numpy()
            assert all(torch.equal(x.template(q)[0],x.template(None)[0]) for q in c["stems"])
            pref=prefix(x,raw)
            step=2 if not controlled else 6
            for role,states in configs.items():
                hidden=torch.cat([write_states(x,pref,c["stems"],states[j:j+step])
                                  for j in range(0,len(states),step)])
                assert hidden.shape==(len(states),4,4,D[m])
                for seed,z in zip(ORDER.get(role,SEEDS),hidden,strict=True):
                    values[name(role,seed)]=pack(z,D[m])
            del pref,raw,hidden
            x.template.cache_clear()
            metadata=write_scores(p,values,dict(input=record,device=torch.cuda.get_device_name(),
                            frames=len(frames),features=digest(frames.contiguous().view(torch.uint8).numpy()),
                            torch=str(torch.__version__)))
        proof["acoustic"].append(metadata["features"])
        proof["parts"].append(metadata["scores"])
        if metadata["device"] not in proof["devices"]:
            proof["devices"].append(metadata["device"])
        if i==0 or (i+1)%20==0:
            print(m,split,"ingestion",i+1,len(rows),round(time.monotonic()-start,1),"s",flush=True)
    # Concatenate without reloading all raw features. Each row was serialized
    # independently, including each question-conditioned alternative.
    extra={}
    files={name(role,s):bytearray() for role,s in tags(m,split) if role in (*LANG,"lab","wide")}
    for i in range(len(rows)):
        z,meta=get_scores(dest_dir/f"{i:04d}.npz")
        assert meta["scores"]==proof["parts"][i]
        for key in files:
            files[key].extend(z[key].tobytes())
        for key in ("q4","native","text"):
            if key in z:
                extra.setdefault(key,[]).append(z[key])
    for tag,buf in files.items():
        proof["files"][tag]=store_bytes(binary(m,split,tag),buf)
    del files
    if controlled:
        q4=np.stack(extra["q4"]) if split=="confirmation" else None
        fit_files(x,m,split,rows,proof,q4)
    if split=="stress":
        ref=OUT/f"{m}-stress-raw.npz"
        z={k:np.stack(extra[k])[:,None] for k in ("native","text")}
        metadata=write_scores(ref,z,dict(lock=lock,model=m))
        proof["raw"]=metadata["scores"]
    packets(m,split,proof)
    freeze(dest,proof)
    print(m,split,"completed",len(rows),"files per alternative",len(proof["files"]),"alternatives",flush=True)


def early_scores(reader,m,buf,ids,kind,batch=32):
    # The only per-request inputs are the addressed record, current question
    # and layout. Address selection is done before calling the reader.
    n=len(buf)
    assert buf.shape==(n,4,8*D[m]) and ids.shape==(n*4,)
    early=np.stack([[t,*OTHER[t]] for t in range(4)])
    if kind in ("cued","tuned"):
        writer_index=early.ravel()
        target_index=np.repeat(np.arange(4),3)
        shape=(n,4,3,2,2)
    else:
        writer_index=np.repeat(np.arange(4),4)
        target_index=np.tile(np.arange(4),4)
        shape=(n,4,4,2,2)
    slot=torch.tensor(writer_index)
    query=torch.tensor(target_index)
    values=torch.from_numpy(buf)
    out=[]
    for idx in torch.arange(n*len(slot)).split(batch):
        row=idx//len(slot)
        j=idx%len(slot)
        h=decode(m,values[row,slot[j]].to(reader.x.device))
        current=ids[4*row+query[j]]
        layouts=2*current[:,None]+torch.arange(2,device=current.device)
        logits=reader(h.repeat_interleave(2,0),layouts.flatten()).view(-1,2,2)
        out.append(logits.cpu().numpy())
    return np.concatenate(out).reshape(shape)


@torch.no_grad()
def read_files(x,m,split,lock):
    x.audio=x.prefix=no_reread
    data_dir=wall(m,split)/"read"
    data_dir.mkdir(exist_ok=True,parents=True)
    record=read(info_file(m,split))
    assert record["lock"]==lock
    packets(m,split,record)
    base=dict(lock=lock,model=m,split=split,ingestion=sha(info_file(m,split)))
    target=archive(m,split)
    if target.with_suffix(".json").exists():
        _,proof=get_scores(target)
        assert all(proof[k]==v for k,v in base.items())
        (check_scores if family(split)=="controlled" else check_human)(m,split)
        return
    rows=manifest(split)
    stems=[c["stems"] for c in rows]
    vocab=sorted({q for names in stems for q in names})
    ids=encode_stems(vocab,stems,x.device)
    readers={t:Direct(x,vocab,T[m],t) for t in (False,True)}
    x.template.cache_clear()
    controlled=family(split)=="controlled"
    if not controlled:
        from review_human import exchange_groups
        indices=exchange_groups(*sample(split))
        swaps=np.empty(len(rows),dtype=int)
        swaps[indices]=indices[:,::-1]
        assert np.array_equal(swaps[swaps],np.arange(len(rows)))
    by_role={}
    parts={}
    then=time.monotonic()
    for role,seed in tags(m,split):
        tag=name(role,seed)
        p=data_dir/(tag+".npz")
        claim=dict(**base,tag=tag,sha=record["files"][tag]["sha"])
        if p.with_suffix(".json").is_file():
            rates,meta=get_scores(p)
            assert meta["input"]==claim
        else:
            chosen=readers[role not in LANG]
            data=np.fromfile(binary(m,split,tag),dtype=np.uint8)
            if role in LINEAR:
                data=data.reshape(len(rows),8*D[m])
                rates={role:score(chosen,m,data,ids,batch=12 if not controlled else 16)}
                if role=="lab":
                    rates["swap_lab"]=score(chosen,m,data[swaps],ids,batch=12)
            else:
                data=data.reshape(len(rows),4,8*D[m])
                key="matched" if role=="reference" else role
                rates={key:early_scores(chosen,m,data,ids,role,batch=12 if not controlled else 24)}
            meta=write_scores(p,rates,dict(input=claim,device=torch.cuda.get_device_name(),torch=str(torch.__version__)))
        parts[tag]=dict(scores=meta["scores"],device=meta["device"],torch=meta["torch"])
        for key,value in rates.items():
            by_role.setdefault(key,[]).append(value)
        print(m,split,tag,"read in",round(time.monotonic()-then,1),"s cumulative",flush=True)
    values={k:np.stack(arr,axis=1) for k,arr in by_role.items()}
    if controlled:
        values={k:v.reshape(len(rows)//4,4,*v.shape[1:]).swapaxes(1,2) for k,v in values.items()}
        if split=="discovery":
            old,_=get_scores(Q/f"{m}-fresh.npz")
            values.update(matched=old["matched"],fixed=old["fixed"],cued=old["intervention"][:,:,:,:,:3])
        if m=="dasheng":
            values["tuned"]=values["cued"]
    elif split=="original":
        old,_=get_scores(NAT/f"{m}-test-ingest.npz")
        values.update(text=old["text"][:,None],native=old["native"][:,None])
    else:
        raw,stamp=get_scores(OUT/f"{m}-stress-raw.npz")
        assert stamp["scores"]==record["raw"] and stamp["lock"]==lock
        values.update(raw)
    if "selected" not in values:
        assert variant(selected(m))==EQUAL
        values["selected"]=values["equal"]
    write_scores(target,values,dict(**base,parts=parts))
    (check_scores if controlled else check_human)(m,split)
    print(m,split,"verified",sha(target),flush=True)


if __name__=="__main__":
    check_guard()
    m,kind,action=sys.argv[1:]
    lock=verify(kind)
    x=load_model(m)
    for split in FAMILIES[kind]:
        {"ingest":ingest,"read":read_files}[action](x,m,split,lock)
