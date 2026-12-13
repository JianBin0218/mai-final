"""Compute a deployable text-memory baseline from the exact pre-question signal with no transcript hints."""
import hashlib
import json
import os
from pathlib import Path
import time

import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from intake_meetings import CACHE, HERE, read, sha, fixed


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    modeldir=HERE.parents[1]/"cache/panel/salmonn_components/whisper"
    assert read(modeldir/"config.json")["_name_or_path"]=="openai/whisper-large-v2"
    # large-v2 weights are already on the workstation. Hash them in chunks to bound host memory.
    weights=hashlib.sha256()
    with (modeldir/"model.safetensors").open("rb") as f:
        while block:=f.read(8*1024*1024):weights.update(block)
    config=dict(model="openai/whisper-large-v2",weights_sha=weights.hexdigest(),cpu_threads=2,
                device="cpu",dtype="float32",do_sample=False,num_beams=1,max_new_tokens=144,language="en",
                windows_sha=sha(HERE/"windows.json"),script_sha=sha(Path(__file__)))
    stamp=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    folder=CACHE/"asr"/stamp;folder.mkdir(exist_ok=True,parents=True)
    model=WhisperForConditionalGeneration.from_pretrained(modeldir,local_files_only=True,low_cpu_mem_usage=True).to("cpu").eval()
    proc=WhisperProcessor.from_pretrained(modeldir,local_files_only=True)
    results=[]
    for r in read(HERE/"windows.json")["cases"]:
        for kind,window in r["wave"].items():
            path=folder/(r["key"]+"-"+kind+".json")
            if not path.exists():
                wav=Path(window["path"]);assert sha(wav)==window["sha256"]
                sig,rate=sf.read(wav,dtype="float32");assert rate==16000 and sig.shape==(24*rate,)
                begin=time.monotonic()
                batch=proc(sig,sampling_rate=rate,return_tensors="pt",return_attention_mask=True)
                ids=model.generate(**batch,language="en",task="transcribe",num_beams=1,
                                   do_sample=False,max_new_tokens=144,return_timestamps=False)
                txt=proc.batch_decode(ids,skip_special_tokens=True)[0].strip()
                fixed(path,dict(key=r["key"],kind=kind,sha256=window["sha256"],text=txt,
                                ms=1000*(time.monotonic()-begin),text_bytes=len(txt.encode()),stamp=stamp))
            item=read(path);assert item["sha256"]==window["sha256"] and item["stamp"]==stamp
            results.append(item)
        print(r["key"],"both windows completed",flush=True)
    fixed(HERE/"asr.json",dict(config=config,rows=results))


if __name__=="__main__":run()
