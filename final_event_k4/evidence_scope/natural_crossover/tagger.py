"""Waveform-only corroboration of the original observer ordering, on CPU."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import wave

from select_pairs import HERE, CACHE, fixed, digest, read

REPO="MIT/ast-finetuned-audioset-10-10-0.4593"
REV="f826b80d28226b62986cc218e5cec390b1096902"
ROOT=CACHE.parent/"audioset_ast"/REV


def download():
    import requests
    ROOT.mkdir(parents=True,exist_ok=True)
    meta=requests.get(f"https://huggingface.co/api/models/{REPO}/revision/{REV}",params={"blobs":"true"},timeout=30)
    meta.raise_for_status();release=meta.json()
    assert release["sha"]==REV
    names={r["rfilename"]:r for r in release["siblings"]}
    hashes={}
    for name in ("config.json","preprocessor_config.json","model.safetensors"):
        r=names[name];p=ROOT/name
        def check(path):
            if path.stat().st_size!=r["size"]:return False
            if "lfs" in r:
                return digest(path)==r["lfs"]["sha256"]
            import hashlib
            b=path.read_bytes()
            return hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()==r["blobId"]
        if not p.exists() or not check(p):
            temp=p.with_suffix(".part")
            with requests.get(f"https://huggingface.co/{REPO}/resolve/{REV}/{name}",stream=True,timeout=(10,120)) as res:
                res.raise_for_status()
                with temp.open("wb") as out:
                    for block in res.iter_content(1024*1024):out.write(block)
            assert check(temp);temp.replace(p)
        hashes[name]=digest(p)
    fixed(HERE/"tagger_weights.json",dict(repo=REPO,revision=REV,sha256=hashes))


def predict():
    import numpy as np
    import torch
    from transformers import AutoFeatureExtractor,AutoModelForAudioClassification
    download()
    torch.set_num_threads(2)
    net=AutoModelForAudioClassification.from_pretrained(ROOT,local_files_only=True).eval()
    extract=AutoFeatureExtractor.from_pretrained(ROOT,local_files_only=True)
    ids={v:k for k,v in net.config.id2label.items()}
    labels=("Speech","Music","Silence")
    index=[ids[v] for v in labels]
    media=read(HERE/"media.json")
    rows=[]
    for clip in sorted(media["clips"],key=lambda x:x["video"]):
        if clip["status"]!="decoded":continue
        p=Path(clip["path"]);assert digest(p)==clip["wav_sha256"]
        with wave.open(str(p),"rb") as f:
            assert f.getparams()[:3]==(1,2,16000)
            signal=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float32)/32768.
        window=160000
        starts=list(range(0,max(1,len(signal)-window+1),80000))
        end=max(0,len(signal)-window)
        if end>starts[-1]:starts.append(end)
        segments=[]
        with torch.inference_mode():
            for start in starts:
                x=extract(signal[start:start+window],sampling_rate=16000,return_tensors="pt")
                prob=net(**x).logits[0,index].sigmoid().tolist()
                segments.append(dict(start=start,**dict(zip(labels,prob))))
        rows.append(dict(video=clip["video"],segments=segments))
    files={r["video"]:r["segments"] for r in rows}
    pairs=[]
    for p in read(HERE/"panel.json")["pairs"]:
        if not all(r["video"] in files for r in p["cases"]):continue
        kind=p["kind"]
        def score(c):
            x=files[c["video"]]
            if kind=="sound":return max(1-v["Silence"] for v in x)
            return max(v["Speech" if kind=="speech" else "Music"] for v in x)
        a,b=[score(c) for c in p["cases"]]
        pairs.append(dict(id=p["id"],kind=kind,negative=a,positive=b,concordant=b>a,tie=a==b))
    fixed(HERE/"acoustic_check.json",dict(files={p.name:digest(p) for p in (HERE/"tagger_weights.json",HERE/"media.json",Path(__file__))},
                                         rows=rows,pairs=pairs))
    for kind in ("sound","speech","music"):
        group=[r for r in pairs if r["kind"]==kind]
        print(kind,sum(r["concordant"] for r in group),"/",len(group),flush=True)


if __name__=="__main__":
    predict()
