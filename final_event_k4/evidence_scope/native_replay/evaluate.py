import csv, hashlib, json, os, sys
from pathlib import Path
from time import perf_counter
HERE=Path(__file__).resolve().parent
OUT=HERE.parent
sys.path.insert(0,str(OUT))
from intake import CACHE
from trace_cost import digest, read
from shared_gate import write_fixed
from acoustic import transcript
import numpy as np
import soundfile as sf
import torch
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

CROSS=OUT/"natural_crossover"
MODEL=Path(os.environ.get("MAI_MODEL_DIR","/tmp2/b12902071/m_final/model"))
ARMS=("flat","roles","bare","empty")


def seal():
    files=[HERE/"PROTOCOL.md",Path(__file__),HERE/"report.py",CROSS/"panel.json",CROSS/"media.json",CROSS/"qwen.json",
           OUT/"acoustic.py",CACHE/"CAP.json",MODEL/"manifest.json",MODEL/"config.json",MODEL/"README.md"]
    obj={str(p):digest(p) for p in files}
    write_fixed(HERE/"frozen.json",obj)
    return digest(HERE/"frozen.json")


def assemble(proc,arm,sig,h,q):
    blocks=np.array_split(sig,(len(sig)+383999)//384000)
    assert sum(map(len,blocks))==len(sig) and max(map(len,blocks))<=384000
    sound=[dict(type="audio",audio_url="local-block-"+str(i)) for i in range(len(blocks))]
    suffix=transcript([],q).removeprefix("User: ")
    if arm=="flat":
        prior=[];text=transcript(h,q)
    else:
        prior=[] if arm=="empty" else [dict(role=role,content=t) for old,reply in h for role,t in (("user",old),("assistant",reply))]
        text=suffix if arm=="roles" else q
    msg=prior+[dict(role="user",content=sound+[dict(type="text",text=text)])]
    prompt=proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
    inputs=proc(text=prompt,audio=blocks,sampling_rate=16000,return_tensors="pt")
    assert len(inputs.input_features)==len(blocks) and inputs.input_ids.shape[0]==1
    return inputs,[len(b) for b in blocks]


def run(mode):
    token=seal();inputs=read(CROSS/"media.json")["clips"]
    clips={r["video"]:r for r in inputs}
    dialogs=read(CACHE/"CAP.json")
    orig={r["id"]:r for r in read(CROSS/"qwen.json")["records"]}
    items=[(p["id"],side,c) for p in read(CROSS/"panel.json")["pairs"] for side,c in enumerate(p["cases"])]
    items.sort(key=lambda x:hashlib.sha256(("native/"+x[2]["video"]).encode()).hexdigest())
    proc=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
    net=None
    if mode!="check":
        assert mode=="qwen" and torch.cuda.device_count()==1 and len(os.sched_getaffinity(0))<=4
        net=Qwen2AudioForConditionalGeneration.from_pretrained(MODEL,local_files_only=True,torch_dtype=torch.bfloat16,device_map={"":0}).eval()
    def generate(arm,sig,h,q):
        if net is not None:torch.cuda.synchronize()
        start=perf_counter()
        enc,sizes=assemble(proc,arm,sig,h,q);n=enc.input_ids.shape[1]
        if net is None:return sizes
        enc=enc.to("cuda");enc["input_features"]=enc["input_features"].to(net.dtype)
        with torch.inference_mode():
            # The archived embedding reader calls the inner LM; its generation defaults
            # differ from those shipped for the top-level conditional model.
            config=net.language_model.generation_config
            eos=net.generation_config.eos_token_id or config.eos_token_id
            pad=eos[0] if isinstance(eos,(list,tuple)) else eos
            assert config.repetition_penalty==1
            out=net.generate(**enc,generation_config=config,eos_token_id=eos,pad_token_id=pad,
                             max_new_tokens=30,do_sample=False,num_beams=1,use_cache=True)
        answer=proc.tokenizer.decode(out[0,n:],skip_special_tokens=True).strip()
        torch.cuda.synchronize()
        return dict(answer=answer,ms=(perf_counter()-start)*1000,input_tokens=n,blocks=sizes)
    if net is not None:
        practice=read(OUT/"native_dev_qwen.json")["rows"][0]["key"].split("-")[0]
        assert practice not in {x[2]["video"] for x in items}
        sig,sr=sf.read(CACHE.parent/"audio"/(practice+".wav"),dtype="float32");assert sr==16000
        generate("roles",sig,[("Was there music?","I am unsure.")],"Can you hear music?")
    rows={};store=CACHE.parent/"native_replay"/token
    if net is not None:store.mkdir(exist_ok=True,parents=True)
    for i,(k,side,c) in enumerate(items):
        clip=clips[c["video"]];wav=Path(clip["path"]);assert digest(wav)==clip["wav_sha256"]
        sig,sr=sf.read(wav,dtype="float32");assert (sr,len(sig),sig.ndim)==(16000,clip["samples"],1)
        d=dialogs[c["release"]];n=c["turn"];h=[(r["question"],r["answer"]) for r in d[:n]];q=d[n]["question"]
        if net is None:
            for a in ARMS:generate(a,sig,h,q)
            continue
        path=store/(c["video"]+".json");order=ARMS[i%4:]+ARMS[:i%4]
        if not path.exists():
            answers={a:generate(a,sig,h,q) for a in order}
            archived={hname: next(r["reply"] for r in orig[k]["rows"] if r["arm"]=="listen" and (r["audio"],r["history"])==(side,idx))
                      for hname,idx in (("matched",side),("empty",-1))}
            write_fixed(path,dict(seal=token,video=c["video"],pair=k,side=side,question=q,archived=archived,arms=answers,
                                  gpu=os.environ["CUDA_VISIBLE_DEVICES"]))
        row=read(path);assert row["seal"]==token and row["video"]==c["video"] and list(row["arms"])==list(order)
        rows[c["video"]]=row
    assert len(items)==40
    if net is not None:write_fixed(HERE/"qwen.json",dict(seal=token,rows=rows))
    print(mode,len(items),"recordings",flush=True)


if __name__=="__main__":run(sys.argv[1])
