import json,os,sys
from pathlib import Path
from time import perf_counter
from study import HERE,OUT,CACHE,MODELS,build,read,digest,write_fixed
from acoustic import old,features,answer,transcript,torch
sys.path.append(str(OUT/"spoken_repairs"))
from evaluate_spoken import text_embedding


@torch.inference_mode()
def run(model):
    assert model in MODELS
    seal=build(); stamp=digest(HERE/"frozen.json"); rows=seal["rows"]
    dest=HERE/(model+".json")
    if dest.exists():
        x=read(dest);assert x["seal"]==stamp and x["model"]==model and set(x["rows"])==set(rows)
        return
    assert digest(CACHE/"CAP.json")==seal["source"]
    data=read(CACHE/"CAP.json")
    bank=CACHE.parent/"waveform_control"/stamp/model
    bank.mkdir(parents=True,exist_ok=True)
    past={r["key"]:next(v["reply"] for v in r["rows"] if (v["history"],v["arm"],v["seed"])==("human","listen",17))
          for r in map(json.loads,(OUT/model/"sessions.jsonl").read_text().splitlines())}
    old.configure(); reader=old.get_model(model)
    def respond(blob,h,q):
        if hasattr(reader.template,"cache_clear"):reader.template.cache_clear()
        torch.cuda.synchronize();start=perf_counter()
        if blob is not None:
            feat,n=features(reader,model,blob);out=answer(reader,model,feat,h,q)
        else:
            n=0
            emb=text_embedding(reader,model,transcript(h,q))
            native=reader.m.base if model=="qwen" else reader.base
            tok=reader.m.proc.tokenizer if model=="qwen" else reader.proc.tokenizer
            eos=native.generation_config.eos_token_id
            lm=reader.m.lm
            if eos is None:eos=lm.generation_config.eos_token_id
            ids=lm.generate(inputs_embeds=emb[None],attention_mask=torch.ones((1,len(emb)),device=emb.device,dtype=torch.long),
                            do_sample=False,num_beams=1,max_new_tokens=30,use_cache=True,eos_token_id=eos,
                            pad_token_id=eos[0] if isinstance(eos,(list,tuple)) else eos)
            out=tok.decode(ids[0].tolist(),skip_special_tokens=True).strip()
        torch.cuda.synchronize()
        return dict(answer=out,chunks=n,encodes=int(blob is not None),ms=(perf_counter()-start)*1000)
    practice=read(OUT/("native_dev_"+model+".json"))["rows"][0]["key"].split("-")[0]
    assert practice not in {r["video"] for r in rows.values()}
    warm=(CACHE.parent/"audio"/(practice+".wav")).read_bytes()
    for blob in (warm,None):respond(blob,[],"Can you hear any music?")
    completed={}
    for k in seal["sequence"]:
        c=rows[k]; donor=rows[c["donor"]]; p=bank/(k+".json")
        if not p.exists():
            src=data[c["release"]];t=c["turn"];h=[(v["question"],v["answer"]) for v in src[:t]]
            blobs={}
            for arm,item in (("aligned",c),("donor",donor)):
                f=Path(item["path"]);assert digest(f)==item["wav_sha"];blobs[arm]=f.read_bytes()
            res={a:respond(blobs.get(a),h,src[t]["question"]) for a in c["order"]}
            for a,item in (("aligned",c),("donor",donor)):
                assert res[a]["chunks"]==(item["samples"]+383999)//384000
            write_fixed(p,dict(seal=stamp,key=k,model=model,device=os.environ["CUDA_VISIBLE_DEVICES"],arms=res,
                               reproduces_original=past[k]==res["aligned"]["answer"]))
        r=read(p); assert r["seal"]==stamp and (r["key"],r["model"])==(k,model) and list(r["arms"])==c["order"]
        completed[k]=r
    write_fixed(dest,dict(seal=stamp,model=model,rows=completed))
    print(model,len(completed),"completed",flush=True)


if __name__=="__main__":run(sys.argv[1])
