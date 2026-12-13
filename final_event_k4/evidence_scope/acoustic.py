"""Full-clip features and short open responses for the three existing acoustic readers."""
import io
import json
import math
import os
import sys
import time
from pathlib import Path
import hashlib

import numpy as np
import torch
import soundfile as sf

from intake import CACHE, OUT
sys.path.insert(0, str((OUT.parent / "resolved_reader").resolve()))
from run_reader import old


def features(reader, model, blob):
    pcm, sr = sf.read(io.BytesIO(blob), dtype="float32")
    assert sr == 16000 and pcm.ndim == 1
    # Equal, contiguous pieces avoid truncation by a 30-second processor and a tiny final window.
    blocks = np.array_split(pcm, math.ceil(len(pcm)/(24*sr)))
    result = []
    for chunk in blocks:
        data = io.BytesIO()
        sf.write(data, chunk, sr, format="WAV", subtype="PCM_16")
        result.append(old.get_features(reader, model, data.getvalue()).detach())
    return torch.cat(result, dim=0), len(blocks)


def transcript(history, query):
    prefix = "\n".join(f"User: {q}\nAssistant: {a}" for q,a in history)
    return ((prefix+"\n") if prefix else "") + f"User: {query}\nAnswer the last question briefly using the soundtrack and the conversation. For a yes/no question, start with Yes or No. If the available evidence cannot answer it, say so."


@torch.inference_mode()
def answer(reader, model, acoustic, history, query):
    head, tail = reader.template(transcript(history, query))
    sequence = torch.cat([head, acoustic.to(reader.dtype), tail])[None]
    native = reader.m.base if model=="qwen" else reader.base
    tokenizer = reader.m.proc.tokenizer if model=="qwen" else reader.proc.tokenizer
    eos = native.generation_config.eos_token_id
    if eos is None:
        eos = reader.m.lm.generation_config.eos_token_id
    pad = eos[0] if isinstance(eos, (tuple,list)) else eos
    ids = reader.m.lm.generate(inputs_embeds=sequence, attention_mask=torch.ones(sequence.shape[:2],device=sequence.device,dtype=torch.long),
                     do_sample=False, num_beams=1, max_new_tokens=30, use_cache=True, eos_token_id=eos, pad_token_id=pad)
    return tokenizer.decode(ids[0].tolist(), skip_special_tokens=True).strip()


def pilot(model):
    old.configure()
    x=old.get_model(model)
    dialogs=json.loads((CACHE/"CAP.json").read_text())
    cases=json.loads((OUT/"sample.json").read_text())["samples"]
    available=[]
    for r in cases:
        path=CACHE.parent/"audio"/(r["video"]+".json")
        if r["split"]=="dev" and path.exists():
            available.append((r,json.loads(path.read_text())))
    # Fixed linkage before reading acoustic outputs. Include a >30s probe if present.
    seeds=["FQAAB-6","0W39H-7","2OJY8-6","SHMU7-2","R1OUC-6","E23CT-9","Z7KC1-8"]
    selection=[(r,p) for r,p in available if r["key"] in seeds]
    assert {r["key"] for r,_ in selection}==set(seeds)
    results=[]
    for r,p in selection:
        target=dialogs[r["release_id"]];idx=r["turn"]
        hist=[(t["question"],t["answer"]) for t in target[:idx]]
        wav=Path(p["path"]).read_bytes()
        assert hashlib.sha256(wav).hexdigest()==p["wav_sha256"]
        with torch.inference_mode():
            torch.cuda.synchronize()
            start=time.perf_counter()
            feat,n=features(x,model,wav)
            pred=answer(x,model,feat,hist,target[idx]["question"])
            torch.cuda.synchronize()
            ms=1000*(time.perf_counter()-start)
        results.append(dict(key=r["key"],duration=p["samples"]/16000,chunks=n,ms=ms,native_reply=pred,features=list(feat.shape)))
        print(model,r["key"],n,"chunks",flush=True)
    (OUT/("native_dev_"+model+".json")).write_text(json.dumps(dict(device=os.environ["CUDA_VISIBLE_DEVICES"],rows=results),indent=2)+"\n")


if __name__=="__main__":
    pilot(sys.argv[1])

