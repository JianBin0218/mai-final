import os,sys,time
from study import D,E,S,MODELS,CACHE,seal,cases,read,digest,write_fixed,pid
import torch
from fact_reader import FactReader
from actions import fact_action

def native_decoder(model):
    from acoustic import old,transcript
    sys.path.append(str(E/"spoken_repairs"))
    from evaluate_spoken import text_embedding
    assert torch.cuda.device_count()==1 and len(os.sched_getaffinity(0))<=4
    old.configure();r=old.get_model(model)
    lm=r.m.lm;t=r.m.proc.tokenizer if model=="qwen" else r.proc.tokenizer
    base=r.m.base if model=="qwen" else r.base;eos=base.generation_config.eos_token_id
    if eos is None:eos=lm.generation_config.eos_token_id
    def respond(h,q):
        if hasattr(r.template,"cache_clear"):r.template.cache_clear()
        torch.cuda.synchronize();start=time.perf_counter()
        emb=text_embedding(r,model,transcript(h,q));ids=lm.generate(inputs_embeds=emb[None],attention_mask=torch.ones((1,len(emb)),device=emb.device,dtype=torch.long),
            do_sample=False,num_beams=1,max_new_tokens=30,use_cache=True,eos_token_id=eos,pad_token_id=eos[0] if isinstance(eos,(tuple,list)) else eos)
        out=t.decode(ids[0].tolist(),skip_special_tokens=True).strip();torch.cuda.synchronize()
        return dict(reply=out,ms=(time.perf_counter()-start)*1000,input_tokens=len(emb))
    return respond

@torch.inference_mode()
def run(model):
    token=seal();rows=cases();settings=read(E/"settings.json");cells=[]
    for k,r in rows.items():
        for condition,v in r["conditions"].items():
            if v["gate"]["action"]=="reuse":cells.append((k,condition))
    assert len(cells)==20
    if model=="flan":
        torch.set_num_threads(2);reader=FactReader("cpu")
        def respond(h,q):
            start=time.perf_counter();a=reader.answer(h,q)
            return dict(reply=a,ms=(time.perf_counter()-start)*1000)
    else:
        assert model in MODELS;respond=native_decoder(model)
    respond([("Was there music?","I heard speech.")],"Was someone speaking?")
    dest=CACHE.parent/"reuse_reader"/token/model;dest.mkdir(exist_ok=True,parents=True);out={}
    for i,(k,c) in enumerate(sorted(cells,key=pid)):
        p=dest/(k+"-"+c+".json");r=rows[k];v=r["conditions"][c];h=v["history"];g=v["gate"];q=r["question"]
        if not p.exists():
            gate_ms=None
            if model=="flan":
                start=time.perf_counter();obs=reader.assess(h,q);choice=fact_action(obs,settings,q);gate_ms=(time.perf_counter()-start)*1000
                assert choice["action"]=="reuse" and choice["facts"]==g["facts"]
            chosen=[h[j-1] for j in g["facts"]];history={"cited":chosen,"full":h};answers={}
            for name in (("full","cited") if i%2 else ("cited","full")):
                answers[name]=dict(**respond(history[name],q),turns=len(history[name]),content_bytes=sum(len(s.encode()) for row in history[name] for s in row))
            write_fixed(p,dict(key=k,cond=c,stamp=token,model=model,gate_ms=gate_ms,answers=answers,replicated_cited=(answers["cited"]["reply"]==g["reply"]) if model=="flan" else None))
        z=read(p);assert (z["key"],z["cond"],z["stamp"],z["model"])==(k,c,token,model);out.setdefault(k,{})[c]=z
    write_fixed(D/(model+".json"),dict(stamp=token,model=model,rows=out))
    print(model,len(cells),"text-only decisions",flush=True)

if __name__=="__main__":
    if sys.argv[1]=="phi4_text":
        from report import judge
        judge()
    else:run(sys.argv[1])
