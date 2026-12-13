"""Run the three seed-dependent archives and read each distinct audio prompt cold once per prefix."""
import importlib.util
import hashlib
import json
import os
from pathlib import Path
import sys
import time

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
# The Voxtral adapter loads another module named score when initializing its model.
spec=importlib.util.spec_from_file_location("answer_support_acoustic_backend",D.parent/"score.py")
backend=importlib.util.module_from_spec(spec);spec.loader.exec_module(backend)
from acoustic import CACHE,OUT,old,features,answer,torch
from actions import decide
from run_reader import Router
SEEDS,headers,sha,store=backend.SEEDS,backend.headers,backend.sha,backend.store
sys.path.insert(0,str(D))
from audit import MASK

def read(p):return json.loads(p.read_text())


@torch.inference_mode()
def main(model):
    frozen=read(OUT/"frozen.json")
    assert all(sha(Path(k))==v for k,v in frozen["files"].items())
    media=read(D/"media.json");assert media["sample_sha"]==sha(D/"sample.json")
    policies=read(D/"policy_test.json");gates={r["key"]:r for r in policies["rows"]}
    audit={r["key"]:r for r in read(D/"prefix_audit.json")["records"]}
    sample=read(D/"sample.json")["cases"];src=read(CACHE/"CAP.json")
    clips={r["video"]:r for r in media["clips"]}
    assert len(clips)==len(gates)==len(audit)==len(sample)
    stamp=hashlib.sha256(" ".join(sha(p) for p in [D/"media.json",D/"policy_test.json",D/"prefix_audit.json",
                OUT/"frozen.json",D/"COST.md",Path(__file__)]).encode()).hexdigest()
    folder=CACHE.parent/"support_readers"/stamp/model;folder.mkdir(parents=True,exist_ok=True)
    old.configure();reader=old.get_model(model);states=old.frozen(model,reader)
    router=Router(read(OUT.parent/"adaptive_route/weights.json"),model)
    warm=Path(read(OUT/"media_all.json")["clips"][0]["path"]).read_bytes()
    wf,_=features(reader,model,warm);answer(reader,model,wf,[],"Can you hear any sounds?");del wf
    results=[];excluded=[]
    for case in sample:
        k=case["key"];v=case["video"];clip=clips[v];p=folder/(k+".json")
        if clip["status"]!="decoded":excluded.append(k);continue
        if p.exists():
            row=read(p);assert row["stamp"]==stamp and row["key"]==k
            results.append(row);continue
        raw=Path(clip["path"]).read_bytes();assert hashlib.sha256(raw).hexdigest()==clip["wav_sha256"]
        t=src[case["release"]];n=case["turn"];q=t[n]["question"];hist=[(r["question"],r["answer"]) for r in t[:n]]
        feat,_=features(reader,model,raw);axes=headers(reader,states,feat,v,hist[0][0]);del feat
        conditions={}
        for label,computed in gates[k]["conditions"].items():
            masked=audit[k]["edits"].get(label,[])
            h=[(x,MASK if i in masked else y) for i,(x,y) in enumerate(hist,1)]
            routes={a:dict(x) for a,x in computed["methods"].items()}
            routes["listen"]=dict(action="read",query=q,ref=0,ms=0.)
            for a in ("topic","frozen"):
                for seed in (SEEDS if a=="frozen" else (17,)):
                    start=time.perf_counter_ns()
                    r=decide(a,h,q,router,axes[seed],seed,None,None)
                    routes[a+str(seed) if a=="frozen" else a]=dict(r,ms=(time.perf_counter_ns()-start)/1e6)
            acoustic={}
            queries={r["query"] for r in routes.values() if r["action"]=="read"}
            for target in sorted(queries,key=lambda x:hashlib.sha256((k+label+x).encode()).digest()):
                if hasattr(reader.template,"cache_clear"):reader.template.cache_clear()
                torch.cuda.synchronize();start=time.perf_counter_ns()
                f,chunks=features(reader,model,raw);response=answer(reader,model,f,h,target);del f
                torch.cuda.synchronize()
                acoustic[target]=dict(reply=response,ms=(time.perf_counter_ns()-start)/1e6,chunks=chunks)
            out={}
            for a,r in routes.items():
                listen=r["action"]=="read"
                query=r.get("query");c=acoustic[query] if listen else {}
                out[a]=dict(action=r["action"],ref=r["ref"],facts=r.get("facts",[r["fact"]] if r.get("fact") else []),
                            reply=c.get("reply",r.get("reply")),acoustic_query=query if listen else None,
                            gate_ms=r["ms"],read_ms=c.get("ms",0.),read=int(listen),
                            chunks=c.get("chunks",0),bytes=len(raw) if listen else 0)
            conditions[label]=dict(executed=acoustic,arms=out)
        row=dict(key=k,stamp=stamp,device=os.environ["CUDA_VISIBLE_DEVICES"],headers=axes,conditions=conditions)
        store(p,row);results.append(row)
    store(D/(model+".json"),dict(model=model,stamp=stamp,results=results,excluded=excluded))
    print(model,len(results),len(excluded),flush=True)

if __name__=="__main__":main(sys.argv[1])
