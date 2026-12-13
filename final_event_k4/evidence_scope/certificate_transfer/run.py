"""Evaluate the primary history-only certificate unchanged on independent paired and human histories."""
from hashlib import sha256
from pathlib import Path
import os
import sys
from time import perf_counter
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from intake import CACHE,OUT
from shared_gate import write_fixed
from trace_cost import digest,read


def manifest():
    from witness import format_case
    order=OUT/"order_control/language.json"
    sample=OUT/"human_followups/sample.json"
    observed=OUT/"human_followups/replacement.json"
    s=read(sample)
    asserts=read(OUT/"structured_test.json")["source"]
    assert asserts==sha256(b"".join((OUT/n).read_bytes() for n in (
        "structured_rater.py","grade.py","judge_weights.json","sample.json","witness.py"))).hexdigest()
    h=read(CACHE/"CAP.json")
    assert digest(CACHE/"CAP.json")==s["screen_sources"][str(CACHE/"CAP.json")]
    labels=read(observed)["cases"]
    packets={};links={};single=set()
    def add(key,history,q,repeat):
        history=[dict(question=a,answer=b) for a,b in history]
        i=sha256(format_case(history,q).encode()).hexdigest()
        p=dict(history=history,question=q)
        assert packets.setdefault(i,p)==p and key not in links
        links[key]=i
        if repeat:single.add(i)
    for r in read(order)["cases"]:
        for branch,v in (r.get("questions") or {}).items():
            add("order/"+r["id"]+"/"+branch,r["history"],v["text"],True)
    for k,r in s["cases"].items():
        n=r["turn"]+1;src=h[r["release"]]
        assert src[n]["question"]==labels[k]["question"]
        add("human/"+k,[(v["question"],v["answer"]) for v in src[:n]],src[n]["question"],labels[k]["next_class"]=="detail")
    assert len(links)==39+84
    payload=dict(protocol=digest(HERE/"PROTOCOL.md"),method=asserts,program=digest(HERE/"run.py"),
            sources={p.name:digest(p) for p in (order,sample,observed)},links=links,packets=packets,single=sorted(single))
    write_fixed(HERE/"manifest.json",payload)
    return payload


def evaluate():
    import torch
    from structured_rater import Reviewer
    from witness import format_case
    spec=manifest(); token=digest(HERE/"manifest.json")
    net=Reviewer()
    folder=CACHE.parent/"certificate_transfer"/token
    folder.mkdir(parents=True,exist_ok=True)
    outputs={}
    for name,size,items in (("batch",5,spec["packets"]),("single",1,spec["single"])):
        ids=sorted(items,key=lambda k:sha256((name+k).encode()).digest())
        rows=[];runs=[]
        for i in range(0,len(ids),size):
            group=ids[i:i+size];path=folder/f"{name}-{i}.json"
            if not path.exists():
                hist=[spec["packets"][k]["history"] for k in group]
                q=[format_case(h,spec["packets"][k]["question"]) for h,k in zip(hist,group)]
                assert [sha256(t.encode()).hexdigest() for t in q]==group
                torch.cuda.synchronize();start=perf_counter();res=net.assess(q,hist)
                torch.cuda.synchronize();ms=1000*(perf_counter()-start)
                write_fixed(path,dict(ids=group,answers=res,elapsed_ms=ms,device=os.environ["CUDA_VISIBLE_DEVICES"]))
            r=read(path);assert r["ids"]==group
            for k,v in zip(group,r["answers"],strict=True):
                cert=v["labels"];hit=bool(cert and cert["route"]=="REUSE")
                if hit:
                    assert cert["quote_check"]["label"]=="yes" and cert["answer"].strip() and cert["evidence"]
                    for proof in cert["evidence"]:
                        idx=proof["row"]-1
                        assert idx>=0 and proof["quote"]==spec["packets"][k]["history"][idx]["answer"]
                rows.append((k,dict(result=v,hit=hit)))
            runs.append(dict(ids=group,elapsed_ms=r["elapsed_ms"],device=r["device"]))
        outputs[name]=dict(rows=dict(rows),runs=runs)
    write_fixed(HERE/"outputs.json",dict(manifest=token,conditions=outputs))


if __name__=="__main__":
    if sys.argv[-1]=="seal":manifest()
    else:evaluate()
