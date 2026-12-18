"""Retrospective test using all 80 unchanged Clotho-AQA recordings from the binary study.

Fit nothing here. Divide the actual feature sequence into relative quarters at ingestion.
Always read the four BF16 vectors with the original 10.25-second position convention, without
duration metadata. Compare the two previously fitted full-width writers with an untrained
quarter prior and rerun Matched, raw input and text alone on the same hardware at ingestion.
The ordinary reader sees only a file and its current question. Reuse the exact 40 original
recording exchanges, the two option orders and the five task criteria including beating text
and the wrong recording. This check includes no selective retrieval or byte-saving test.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from cohorts import BUILD,HERE,K,read,sha,get_scores,write_scores
from selection import MODELS,SEEDS
from integrity import T,WIDTH,OUT
from anchors import item

A = K/"reuse"
sys.path.insert(0,str(A.resolve()))
from crowd_report import scoring,invariant,Clusters,FIELDS
from nat_report import verdict,pair_hits

HUMAN = OUT/"human"
PLAN = A/"field_plan.json"
SOURCE = A/"field.json"


def inputs(m):
    design = read(PLAN)
    meta = read(SOURCE)
    earlier = read(A/"field_decision.json")
    assert earlier["plan"]==sha(PLAN) and earlier["inputs"]==sha(SOURCE)
    assert earlier["models"][m]==sha(A/m/"field_results.json")
    assert design["seeds"]==list(SEEDS) and design["swap"]==meta["swaps"]
    keys = design["inputs"]
    records = {r["key"]:r for r in meta["recordings"]}
    assert len(keys)==len(set(keys))==len(records)==80 and set(records)==set(keys)
    clips = [records[k] for k in keys]
    assert len({c["author"] for c in clips})==len({c["wave"] for c in clips})==80
    for c in clips:
        assert len(c["stems"])==len(set(c["stems"]))==4 and sum(c["bits"])==2
        assert c["bits"]==[int(n>=2) for n in c["yes"]]
    swap = [keys.index(design["swap"][k]) for k in keys]
    assert all(i!=j and swap[j]==i for i,j in enumerate(swap))
    identity = dict(model=m,bytes=8*WIDTH[m],geometry=T[m],plan=sha(PLAN),source=sha(SOURCE),
        revision=read(K/"coupling/fit_design.json")["revisions"][m],
        training=sha(K/f"coupling/{m}/fit/complete.json"),
        writers=[sha(OUT/f"writers/{m}-{s}.npz") for s in SEEDS],bank=sha(A/m/"frame_pca.npz"),
        keys=keys,seeds=list(SEEDS),waves=[c["wave"] for c in clips])
    return identity,clips,swap


def stored(m):
    identity,clips,swap = inputs(m)
    weights = [f"width-{s}" for s in SEEDS]+["quarter"]
    data,meta = get_scores(HUMAN/f"{m}-reference.npz")
    assert meta["identity"]==identity and set(data)=={"matched","text","native"}
    assert data["matched"].shape==(80,6,4,4,2,2) and data["text"].shape==data["native"].shape==(80,4,2,2)
    assert set(weights)==set(meta["files"]) and len(meta["frames"])==len(meta["features"])==80
    assert all(n>T[m] for n in meta["frames"]) and all(len(v)==64 for v in meta["features"])
    assert all(len(v)==64 for v in meta["files"].values())
    return clips,swap,data,meta


def records(m,meta):
    for tag,sig in meta["files"].items():
        path = BUILD/"human"/m/(tag+".bin")
        assert sha(path)==sig and path.stat().st_size==80*8*WIDTH[m]
        yield tag,np.fromfile(path,dtype="u1").reshape(80,8*WIDTH[m])


def ingest(x,m):
    import torch
    from codec import arrays
    from full_width import FullWidthWriter,compile_width,quarter_record
    from reader import checkpoints
    from crowd_score import writer,direct
    file = HUMAN/f"{m}-reference.npz"
    if file.is_file() and file.with_suffix(".json").exists():
        *_,meta = stored(m)
        assert len(list(records(m,meta)))==7
        return
    identity,clips,_ = inputs(m)
    folder = BUILD/"human"/m
    folder.mkdir(parents=True,exist_ok=True)
    bank = arrays(A/m/"frame_pca.npz")
    weights = {s:arrays(OUT/f"writers/{m}-{s}.npz") for s in SEEDS}
    writers = {f"width-{s}":FullWidthWriter(m,compile_width(m,bank,p)) for s,p in weights.items()}
    matched = checkpoints(m,SEEDS,"matched",x.device)
    buffers = {k:bytearray() for k in [*writers,"quarter"]}
    data = {k:[] for k in ("matched","text","native")}
    features,frames = [],[]
    with torch.no_grad():
        for i,c in enumerate(clips):
            assert sha(Path(c["path"]))==c["wave"]
            raw = x.audio(c["path"])
            x.audio.cache_clear()
            a = raw.cpu()
            features.append(hashlib.sha256(a.contiguous().view(torch.uint8).numpy()).hexdigest())
            frames.append(len(a))
            for tag,v in writers.items():
                buffers[tag].extend(v.ingest(a))
            buffers["quarter"].extend(quarter_record(a.float()))
            stems = c["stems"]
            data["matched"].append(writer(x,raw,stems,matched,True).float().cpu().numpy())
            data["text"].append(direct(x,None,stems).float().cpu().numpy())
            data["native"].append(direct(x,raw,stems).float().cpu().numpy())
            x.template.cache_clear()
            del raw,a
            if i==0 or (i+1)%20==0:
                print(m,"human reference",i+1,flush=True)
    files = {}
    for tag,buf in buffers.items():
        path = folder/(tag+".bin")
        path.write_bytes(buf)
        files[tag] = sha(path)
    proof = dict(identity=identity,files=files,frames=frames,features=features,
                 device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    write_scores(file,{k:np.stack(v) for k,v in data.items()},proof)
    stored(m)


def retrieve(x,m):
    import torch
    from four import Direct,encode_stems,no_reread
    from read_fixed import score
    x.audio = x.prefix = no_reread
    clips,swap,_,meta = stored(m)
    target = HUMAN/f"{m}-questions.npz"
    if target.is_file() and target.with_suffix(".json").exists():
        _,proof = get_scores(target)
        assert proof["ingestion"]==meta
        return
    stems = [c["stems"] for c in clips]
    vocab = sorted({q for row in stems for q in row})
    reader = Direct(x,vocab,T[m],True)
    ids = encode_stems(vocab,stems,x.device)
    data = {}
    for tag,buf in records(m,meta):
        # Same current prompt on the same or the duration-matched exchanged file.
        data[tag] = score(reader,m,buf,ids)
        data["swap_"+tag] = score(reader,m,buf[swap],ids)
        print(m,"human read",tag,flush=True)
    write_scores(target,data,dict(ingestion=meta,device=torch.cuda.get_device_name(),
                 torch=str(torch.__version__),calls_per_request=1))


def compare(m):
    clips,swap,base,meta = stored(m)
    new,proof = get_scores(HUMAN/f"{m}-questions.npz")
    assert proof["ingestion"]==meta and proof["calls_per_request"]==1
    assert all(a.shape==(80,4,2,2) and np.isfinite(a).all() for a in new.values())
    assert set(new)=={p+k for p in ("","swap_") for k in meta["files"]}
    labels = [min(c["key"],clips[swap[i]]["key"]) for i,c in enumerate(clips)]
    assert len(set(labels))==40
    draw = Clusters(labels,read(PLAN)["bootstrap"])
    models = ("full_width","quarter")
    raw = dict(matched=base["matched"],text=base["text"][:,None],native=base["native"][:,None])
    for p in ("","swap_"):
        raw[p+"full_width"] = np.stack([new[f"{p}width-{s}"] for s in SEEDS],axis=1)
        raw[p+"quarter"] = new[p+"quarter"][:,None]
    old = {k:[] for k in base}
    changed = 0
    for i,c in enumerate(clips):
        datum = item(A/m/"field_write",c["key"])["result"]
        assert datum["archive"]["wave"]==c["wave"] and datum["archive"]["frames"]==meta["frames"][i]
        changed += int(datum["archive"]["features"]!=meta["features"][i])
        for key in base:
            old[key].append(datum["scores"][key])
    flips = {key:int(np.sum((a[...,1]>a[...,0])!=(np.asarray(old[key])[...,1]>np.asarray(old[key])[...,0])))
             for key,a in base.items()}
    values = {}
    for name,x in raw.items():
        groups = []
        for c,a in zip(clips,x,strict=True):
            v = a if name=="matched" else invariant(a)
            stats = scoring(v,c["bits"])
            pair_hits(v,c["bits"])
            if name!="matched":
                assert np.array_equal(stats["redirect_pair"],stats["match_pair"])
            groups.append(stats)
        values[name] = {f:np.stack([r[f] for r in groups]) for f in FIELDS}
    summary = {k:{f:draw.ci(v) for f,v in d.items()} for k,d in values.items()}
    contrasts = {}
    for k in models:
        for b in ("matched","text","swap_"+k,"native",*(["quarter"] if k=="full_width" else [])):
            contrasts[k+"-"+b] = {f:draw.ci(v-values[b][f]) for f,v in values[k].items()}
    decisions = {mode:{k:verdict(summary,contrasts,k,mode) for k in models} for mode in ("groups","crossed")}
    print(m,"human",*(f"{k} {r['redirect_pair']['mean']:.2f}" for k,r in summary.items()),
          decisions["groups"]["full_width"],flush=True)
    return dict(summary=summary,contrasts=contrasts,decisions=decisions,features_changed=changed,
                choices_changed=flips,recordings=80,exchanges=40,frames=[min(meta["frames"]),max(meta["frames"])])


if __name__=="__main__":
    assert __debug__
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    result = dict(models={m:compare(m) for m in MODELS},resampling=read(PLAN)["bootstrap"])
    if args.out:
        args.out.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    else:
        assert result==read(HERE/"human.json")
        print("Verified the retrospective check on the 80 natural recordings")
