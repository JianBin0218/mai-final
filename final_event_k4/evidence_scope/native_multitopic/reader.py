import os,sys
from time import perf_counter
from study import D,E,R,CACHE,Path,read,digest,write_fixed,freeze,hid
import importlib.util
spec=importlib.util.spec_from_file_location("native_prompt_reader",E/"native_replay/evaluate.py")
native=importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
from transformers import AutoProcessor,Qwen2AudioForConditionalGeneration
import soundfile as sf
import torch
assemble=native.assemble
MODEL=native.MODEL

def run(mode):
    plan,rows,media=freeze(); seal=digest(D/"frozen.json")
    proc=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
    net=None
    if mode=="qwen":
        assert torch.cuda.device_count()==1 and len(os.sched_getaffinity(0))<=4
        net=Qwen2AudioForConditionalGeneration.from_pretrained(MODEL,local_files_only=True,torch_dtype=torch.bfloat16,device_map={"":0}).eval()
    def generate(arm,sig,history,question):
        if net is not None:torch.cuda.synchronize()
        t=perf_counter(); enc,blocks=assemble(proc,arm,sig,history,question);n=enc.input_ids.shape[1]
        if net is None:return
        enc=enc.to("cuda");enc["input_features"]=enc["input_features"].to(net.dtype);cfg=net.language_model.generation_config
        assert cfg.repetition_penalty==1
        eos=net.generation_config.eos_token_id or cfg.eos_token_id;pad=eos[0] if isinstance(eos,(list,tuple)) else eos
        with torch.inference_mode():
            out=net.generate(**enc,generation_config=cfg,eos_token_id=eos,pad_token_id=pad,max_new_tokens=30,do_sample=False,num_beams=1,use_cache=True)
        answer=proc.tokenizer.decode(out[0,n:],skip_special_tokens=True).strip();torch.cuda.synchronize()
        return dict(answer=answer,ms=1000*(perf_counter()-t),blocks=blocks,read=1,tokens=n)
    if net is not None:
        warm=read(E/"native_dev_qwen.json")["rows"][0]["key"].split("-")[0];assert warm not in media
        sig,sr=sf.read(CACHE.parent/"audio"/(warm+".wav"),dtype="float32");assert sr==16000
        generate("roles",sig,[("Was there music?","I am unsure.")],"Can you hear music?")
    signals={}
    for v,c in media.items():
        wav=Path(c["path"]);assert digest(wav)==c["wav_sha256"]
        sig,sr=sf.read(wav,dtype="float32");assert (sr,len(sig),sig.ndim)==(16000,c["samples"],1)
        signals[v]=sig
    store=CACHE.parent/"native_multitopic"/seal;store.mkdir(parents=True,exist_ok=True)
    arms=[(a,s) for a in ("roles","bare") for s in ("aligned","donor")];done={}
    for i,k in enumerate(sorted(plan,key=hid)):
        path=store/(k+".json");p=plan[k];r=rows[k];order=arms[i%4:]+arms[:i%4]
        if not path.exists() or net is None:
            answers={}
            for arm,s in order:
                v=p["video"] if s=="aligned" else p["donor"]
                answers[arm+"/"+s]=generate(arm,signals[v],r["history"],r["question"])
            if net is not None:write_fixed(path,dict(key=k,seal=seal,arms=answers))
        if net is not None:
            t=read(path);assert t["seal"]==seal and t["key"]==k and len(t["arms"])==4
            done[k]=t
    if net is not None:write_fixed(D/"qwen.json",dict(seal=seal,gpu=os.environ["CUDA_VISIBLE_DEVICES"],rows=done))
    print(mode,len(rows),"complete",flush=True)
if __name__=="__main__":run(sys.argv[1])
