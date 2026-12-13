"""Second, option-order-balanced observer agreement measure on the native prompt transfer."""
from collections import Counter
from study import D,E,R,CACHE,Path,read,digest,write_fixed,hid,freeze
from grade import Grader
import sys

def seal():
    paths=(D/"frozen.json",Path(__file__),E/"judge_weights.json",E/"grade.py")
    write_fixed(D/"grade_frozen.json",{str(p):digest(p) for p in paths})
    return digest(D/"grade_frozen.json")

def score():
    stamp=seal();plan,rows,_=freeze()
    raw=read(D/"qwen.json");blind=read(D/"blind.json")
    assert blind["archive"]==digest(D/"qwen.json") and raw["seal"]==digest(D/"frozen.json")
    bank=blind["items"];src=read(CACHE/"CAP.json"); labels={};net=Grader()
    store=CACHE.parent/"native_multitopic"/stamp/"judge";store.mkdir(exist_ok=True,parents=True)
    keys=sorted(bank)
    for i in range(0,len(keys),6):
        block=keys[i:i+6];missing=[k for k in block if not (store/(k+".json")).exists()]
        if missing:
            batch=[]
            for k in missing:
                b=bank[k];assert hid(b)==k
                batch.append(dict(task="answer",history=b["history"],question=b["question"],reference=b["reference"],response=b["answer"]))
            for k,v in zip(missing,net.score(batch),strict=True):write_fixed(store/(k+".json"),dict(id=k,**v))
        for k in block:
            labels[k]=read(store/(k+".json"));assert labels[k]["id"]==k
    groups={};items={};audit=read(R/"observer_audit.json")["rows"]
    for k,r in rows.items():
        ref=src[r["release"]][r["turn"]]["answer"];items[k]={}
        for arm,a in raw["rows"][k]["arms"].items():
            b=dict(history=r["history"],question=r["question"],reference=ref,answer=a["answer"])
            items[k][arm]=hid(b);assert items[k][arm] in labels
    for scope in ("all","determinate"):
        use=[k for k in items if scope=="all" or audit[k]["reference_quality"]=="determinate"]
        groups[scope]={}
        for arm in items[use[0]]:
            g=[labels[items[k][arm]] for k in use]
            groups[scope][arm]=dict(n=len(g),grades=dict(Counter(v["label"] for v in g)),agree=sum(v["both_orders_agree"] for v in g))
    write_fixed(D/"independent.json",dict(grade_seal=stamp,blind=digest(D/"blind.json"),scores=labels,items=items,groups=groups))

if __name__=="__main__":
    if sys.argv[1]=="seal":seal()
    else:score()
