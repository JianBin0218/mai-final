import io
import os
from pathlib import Path
from time import perf_counter_ns
import wave

from memory import HERE, OUT, CACHE, CROSS, digest, fixed, read, pack
from tagger import ROOT
from after_job import wait


def encode(blob,extract,net,indices):
    import numpy as np
    with wave.open(io.BytesIO(blob),"rb") as f:
        assert f.getparams()[:3]==(1,2,16000)
        signal=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float32)/32768.
    last=max(0,len(signal)-160000)
    starts=list(range(0,last+1,80000))
    if last>starts[-1]:starts.append(last)
    segments=[]
    for start in starts:
        x=extract(signal[start:start+160000],sampling_rate=16000,return_tensors="pt")
        prob=net(**x).logits[0,indices].sigmoid().tolist()
        segments.append(dict(zip(("Speech","Music","Silence"),prob)))
    return pack(segments)


def main():
    assert wait("evidence-bytes-media",OUT.parent/"tmp/evidence-bytes-media.exit")==0
    import torch
    from transformers import AutoFeatureExtractor,AutoModelForAudioClassification
    assert os.getenv("CUDA_VISIBLE_DEVICES")==""
    torch.set_num_threads(2)
    weights=read(CROSS/"tagger_weights.json")
    assert all(digest(ROOT/k)==v for k,v in weights["sha256"].items())
    frozen=read(HERE/"frozen.json")
    assert all(digest(Path(k))==v for k,v in frozen["files"].items())
    ref=read(HERE/"references.json")
    assert ref["sample_sha"]==digest(HERE/"sample.json")
    x=AutoFeatureExtractor.from_pretrained(ROOT,local_files_only=True)
    net=AutoModelForAudioClassification.from_pretrained(ROOT,local_files_only=True).eval()
    ids={v:k for k,v in net.config.id2label.items()}
    indices=[ids[k] for k in ("Speech","Music","Silence")]
    root=CACHE.parent/"acoustic_bytes"/(digest(Path(__file__))[:16]+digest(HERE/"frozen.json")[:16])
    root.mkdir(exist_ok=True,parents=True)
    rows=[]
    with torch.inference_mode():
        dev=read(CROSS/"acoustic_check.json")["rows"][0]
        warm=Path(CACHE.parent/"audio"/(dev["video"]+".wav")).read_bytes()
        assert encode(warm,x,net,indices)==pack(dev["segments"])
        for c in read(HERE/"media.json")["clips"]:
            if c["status"]!="decoded":continue
            file=root/(c["video"]+".bin");log=root/(c["video"]+".json")
            if log.exists():
                row=read(log);assert digest(file)==row["sha"] and row["wav_sha"]==c["wav_sha256"]
            else:
                wav=Path(c["path"]);blob=wav.read_bytes()
                assert digest(wav)==c["wav_sha256"]
                start=perf_counter_ns();payload=encode(blob,x,net,indices)
                ms=(perf_counter_ns()-start)/1e6
                assert len(payload)==3
                part=file.with_suffix(".part");part.write_bytes(payload);part.replace(file)
                row=dict(video=c["video"],path=str(file),values=list(payload),sha=digest(file),ms=ms,wav_sha=c["wav_sha256"])
                fixed(log,row)
            rows.append(row)
    fixed(HERE/"archives.json",dict(media_sha=digest(HERE/"media.json"),freeze_sha=digest(HERE/"frozen.json"),
                                     writer_sha=digest(Path(__file__)),clips=rows))
    print(len(rows),"three-byte archives",flush=True)


if __name__=="__main__":main()
