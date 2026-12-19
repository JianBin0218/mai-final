"""Cache the frozen encoder outputs of the two training corpora and development set.

The training set starts with the same 192 clips in both cases. The following
1,152 are the exact ESC mixtures used in the Fixed and Cued screens. No
question, candidate writer, fitted model response, or test clip is used here.
"""
from pathlib import Path
import os
import sys
import time

import numpy as np
from paired import K, HERE, BUILD, read, sha
from sources import freeze

WORK = BUILD/"review"
OUT = HERE/"evidence/review"
CORPORA = ("wider","varied")
EXPANDED = {
    "wider": ("expanded","8988e100c6a498ebb1c5cb3b2d3788abd7a465f34c3153b6ea2a506c124c1015"),
    "varied": ("varied","897a38c19d2f89f610d8a8d4873e547704bcbcd17338a176f185d35bb4f7e411")
}
SHAPE = {"qwen":(256,4096),"dasheng":(51,3584)}


def sources(split):
    if split=="original":
        waves=read(K/"waveform_sha256.json")["esc"]
        return [(Path(c["path"]),waves[c["path"]]) for c in read(K/"coupling/training.json")]
    if split=="dev":
        return [(Path(c["path"]),c["wave"]) for g in read(K/"coupling/mixtures.json")["FSD"][:32]
                for c in g["clips"][::2]]
    name,expected=EXPANDED[split]
    root=BUILD/name
    assert sha(root/"waves.json")==expected
    rows=read(root/"waves.json")
    assert [c["index"] for c in rows]==list(range(192))*6
    return [(root/c["name"],c["wave"]) for c in rows]


def batches(m,split):
    rows=sources(split)
    n={"original":192,"dev":128,**dict.fromkeys(CORPORA,1152)}[split]
    assert len(rows)==n
    for start in range(0,n,32):
        tag=WORK/m/"encoded"/f"{split}-{start:04d}"
        yield tag,rows[start:start+32]


def check(tag,m,rows):
    proof=read(tag.with_suffix(".json"))
    assert proof["waves"]==[h for _,h in rows] and proof["model"]==m
    path=tag.with_suffix(".bf16")
    assert path.stat().st_size==len(rows)*2*np.prod(SHAPE[m])
    assert sha(path)==proof["features"]
    return proof


def features(m,split):
    import torch
    fields=[split] if split not in CORPORA else ["original",split]
    out=torch.empty(({"dev":128,"original":192}.get(split,1344),*SHAPE[m]),dtype=torch.bfloat16)
    start=0
    for field in fields:
        for tag,rows in batches(m,field):
            check(tag,m,rows)
            block=torch.from_file(str(tag.with_suffix(".bf16")),shared=False,
                     size=int(len(rows)*np.prod(SHAPE[m])),dtype=torch.bfloat16)
            out[start:start+len(rows)].copy_(block.view(-1,*SHAPE[m]))
            start+=len(rows)
    assert len(out)==start
    return out


def encode(m):
    import torch
    from worker import check_guard,load_model
    check_guard()
    x=load_model(m)
    cfg=x.m.lm.config
    print("attention",cfg.num_hidden_layers,cfg.num_key_value_heads,cfg.hidden_size,cfg.num_attention_heads)
    start=time.monotonic()
    index={}
    for split in ("original","dev","varied","wider"):
        for tag,rows in batches(m,split):
            tag.parent.mkdir(exist_ok=True,parents=True)
            if not tag.with_suffix(".json").exists():
                with tag.with_suffix(".part").open("wb") as f, torch.no_grad():
                    for p,h in rows:
                        assert sha(p)==h
                        a=x.audio(str(p))
                        assert a.shape==SHAPE[m] and a.dtype==torch.bfloat16 and torch.isfinite(a).all()
                        f.write(a.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
                        x.audio.cache_clear()
                dest=tag.with_suffix(".bf16")
                tag.with_suffix(".part").replace(dest)
                freeze(tag.with_suffix(".json"),dict(model=m,waves=[h for _,h in rows],features=sha(dest),
                           device=torch.cuda.get_device_name(),torch=str(torch.__version__)))
            index[tag.name]=check(tag,m,rows)
            print(m,tag.name,round(time.monotonic()-start,1),torch.cuda.max_memory_allocated()//2**20,flush=True)
    OUT.mkdir(exist_ok=True,parents=True)
    freeze(OUT/f"{m}-encoder.json",dict(files=index,program=sha(Path(__file__)),
           revision=read(K/"coupling/fit_design.json")["revisions"][m],shape=SHAPE[m]))


if __name__=="__main__":
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    encode(sys.argv[1])
