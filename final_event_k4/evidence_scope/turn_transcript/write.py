from hashlib import sha256
import os,sys,time
from pathlib import Path
D=Path(__file__).resolve().parent
E=D.parent
S=E/"spoken_reference"
sys.path.insert(0,str(E/"spoken_repairs"))
from intake_meetings import read,fixed,sha,CACHE
import numpy as np
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration,WhisperProcessor

def seal():
    files=[S/"pcm_media.json",S/"transfer_results.json",S/"transfer_summary.json",S/"transfer_blind.json",S/"transfer_grades.csv",S/"QUOTE.md",
           E/"spoken_repairs/asr.json",D/"PROTOCOL.md",D/"grade.py",Path(__file__)]
    fixed(D/"frozen.json",{str(f):sha(f) for f in files})
    return sha(D/"frozen.json")

@torch.inference_mode()
def run():
    token=seal()
    assert len(os.sched_getaffinity(0))<=4
    torch.set_num_threads(2)
    weights=E.parent/"cache/panel/salmonn_components/whisper"
    cfg=read(E/"spoken_repairs/asr.json")["config"]
    h=sha256()
    with (weights/"model.safetensors").open("rb") as f:
        while block:=f.read(8*1024*1024):h.update(block)
    assert h.hexdigest()==cfg["weights_sha"] and read(weights/"config.json")["_name_or_path"]==cfg["model"]
    media=read(S/"pcm_media.json"); assert media["stamp"]==sha(S/"transfer_results.json")
    model=WhisperForConditionalGeneration.from_pretrained(weights,local_files_only=True,low_cpu_mem_usage=True).to("cpu").eval()
    proc=WhisperProcessor.from_pretrained(weights,local_files_only=True)
    cache=CACHE/"clarification_asr"/token;cache.mkdir(parents=True,exist_ok=True);items={}
    for r in media["cases"]:
        seq={}
        for a in ("actual","previous","shifted"):
            clip=r["wave"][a];p=cache/(r["key"]+"-"+a+".json");wav=Path(clip["path"])
            assert sha(wav)==clip["sha256"]
            if not p.exists():
                signal,sr=sf.read(wav,dtype="float32")
                assert sr==16000 and len(signal)==clip["end_sample"]-clip["start_sample"]
                chunks=np.array_split(signal,(len(signal)+383999)//384000);texts=[];caps=[];start=time.perf_counter()
                for chunk in chunks:
                    data=proc(chunk,sampling_rate=sr,return_tensors="pt",return_attention_mask=True)
                    ids=model.generate(**data,language="en",task="transcribe",num_beams=1,do_sample=False,max_new_tokens=144,return_timestamps=False)
                    texts.append(proc.batch_decode(ids,skip_special_tokens=True)[0].strip())
                    caps.append(int(ids[0,-1])!=model.config.eos_token_id)
                txt=" ".join(t for t in texts if t)
                fixed(p,dict(stamp=token,key=r["key"],arm=a,sha256=clip["sha256"],text=txt,text_bytes=len(txt.encode()),pcm_bytes=wav.stat().st_size,
                           ms=1000*(time.perf_counter()-start),samples=[len(v) for v in chunks],blocks=texts,lacks_terminal_eos=caps))
            x=read(p);assert x["stamp"]==token and x["key"]==r["key"] and x["arm"]==a and x["sha256"]==clip["sha256"]
            seq[a]=x
        items[r["key"]]=seq;print(r["key"],flush=True)
    assert len(items)==26
    fixed(D/"archives.json",dict(stamp=token,whisper=cfg["weights_sha"],rows=items))
if __name__=="__main__":run()
