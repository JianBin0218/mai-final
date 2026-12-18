"""Verify the proposed parents, then render new sequential mixtures. No model calls."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import numpy as np
import soundfile as sf
from availability import A, HERE, K, pool, allocate
from sources import read, sha, save
import fetch
from render import fingerprint, RATE, SLOT, GAP
from expand import get_paths

BUILD = HERE / "build"
ROOT = BUILD / "fresh"
PROPOSAL = "463ebf608e296e9143596a92b76ecf979f181b90c650736fc4c60ae0032006ac"


def groups():
    path = BUILD / "proposed.json"
    if not path.is_file():
        frozen = HERE/"evidence/parents.json"
        BUILD.mkdir(exist_ok=True)
        save(path,read(frozen) if frozen.is_file() else allocate(*pool()))
    assert sha(path)==PROPOSAL
    return read(path)["groups"]


def history():
    prior = set(read(A/"field_history.json")["pcm"])
    for name in ("crowd.json", "field.json", "reply_inputs.json"):
        prior.update(r["pcm"] for r in read(A/name)["recordings"])
    paths = get_paths()
    items = read(HERE/"training_sources.json")
    chosen = {r["name"] for g in items["groups"] for r in g["sources"]}
    assert len(chosen)==items["distinct"]
    declared = read(HERE/"training_pcm.json")
    assert set(declared)==chosen
    for name in sorted(chosen):
        pcm = fingerprint(paths[name])
        assert declared[name]==pcm
        prior.add(pcm)
    return prior


def download(sources,root=ROOT):
    (root/"audio").mkdir(parents=True,exist_ok=True)
    fetch.C = root
    flat = [r for g in sources for r in g]
    failures = []
    with ThreadPoolExecutor(max_workers=3) as executor:
        for i,out in enumerate(executor.map(fetch.fetch,flat),1):
            if out:
                failures.append(out)
            if i%64==0:
                print("verified",i,"attempts, failures",len(failures),flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} incomplete downloads. Keep the same IDs.")


def signal(row,root=ROOT):
    path = root/"audio"/row["name"]
    assert sha(path)==row["sha256"] and path.stat().st_size==row["bytes"]
    x,sr = sf.read(path,dtype="float64")
    assert sr==RATE and x.ndim==1 and .299<=len(x)/RATE<=5 and np.isfinite(x).all()
    y = np.zeros(SLOT)
    start = (SLOT-len(x))//2
    y[start:start+len(x)] = x
    rms = np.sqrt(np.mean(y*y))
    assert rms>0
    return y/rms,dict(frames=len(x),start=start,pcm=fingerprint(path),sha256=sha(path),rms=rms)


def create(sources,prior,root=ROOT,proposal=PROPOSAL):
    (root/"mixtures").mkdir(exist_ok=True)
    ids = {}
    for i,g in enumerate(sources):
        for entry in g:
            key = fingerprint(root/"audio"/entry["name"])
            ids.setdefault(key,[]).append(i)
    excluded = sorted({i for k,v in ids.items() if len(v)>1 or k in prior for i in v})
    kept = []
    for i,g in enumerate(sources):
        if i in excluded:
            continue
        raw, stats = zip(*(signal(r,root) for r in g))
        gain = .94/(max(abs(v).max() for v in raw[:2])+max(abs(v).max() for v in raw[2:]))
        clips = []
        for a in (0,1):
            for b in (2,3):
                x = np.zeros(2*SLOT+GAP)
                x[:SLOT],x[-SLOT:] = gain*raw[a],gain*raw[b]
                assert abs(x).max()<=.940000001
                pcm = np.rint(32767*x).astype("<i2")
                path = root/"mixtures"/f"fresh-{i:02}-{a}{b}.wav"
                if not path.exists():
                    sf.write(path,pcm,RATE,subtype="PCM_16")
                v, rate = sf.read(path,dtype="int16")
                assert rate==RATE and np.array_equal(v,pcm)
                clips.append(dict(slots=[a,b],bits=[int(j in (a,b)) for j in range(4)],
                                  stems=[r["stem"] for r in g],path=str(path),wave=sha(path)))
        kept.append(dict(index=i,strict=all(r["strict"] for r in g),gain=gain,sources=stats,clips=clips))
    assert len({c["wave"] for g in kept for c in g["clips"]})==4*len(kept)
    info = dict(proposal=proposal,requested=len(sources),distinct_pcm=len(ids),prior=len(prior),
                excluded=excluded,groups=kept)
    save(root/"waves.json",info)
    print("kept",len(kept),"excluded",excluded,"fully new uploader quartets",sum(g["strict"] for g in kept),
          "SHA-256",sha(root/"waves.json"))


if __name__=="__main__":
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    sources = groups()
    if "--download" in sys.argv:
        download(sources)
    if "--render" in sys.argv:
        create(sources,history())
