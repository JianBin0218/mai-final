from collections import Counter,defaultdict
from statistics import mean
import csv,sys
import numpy as np
from study import D,E,R,CACHE,digest,read,write_fixed,hid,freeze

def run(mode):
    plan,rows,_=freeze()
    data=read(D/"qwen.json");assert data["seal"]==digest(D/"frozen.json") and rows.keys()==data["rows"].keys()
    src=read(CACHE/"CAP.json");aud=read(R/"observer_audit.json")["rows"];forms=read(R/"eligibility.json")["rows"]
    packets={};joins={}
    for k,r in rows.items():
        turn=src[r["release"]][r["turn"]];assert turn["question"]==r["question"]
        joins[k]={}
        for arm,t in data["rows"][k]["arms"].items():
            packet=dict(history=r["history"],question=r["question"],reference=turn["answer"],answer=t["answer"])
            key=hid(packet);assert packets.setdefault(key,packet)==packet
            joins[k][arm]=key
    write_fixed(D/"blind.json",dict(items={k:packets[k] for k in sorted(packets)},archive=digest(D/"qwen.json")))
    if mode=="pack":print(len(packets),"unique");return
    with (D/"review.csv").open() as f: rr=list(csv.DictReader(f))
    labels={r["id"]:r["grade"] for r in rr};assert len(rr)==len(packets) and labels.keys()==packets.keys()
    assert set(labels.values())<={"full","partial","conflict","nonanswer"}
    results={}
    for label in ("all","determinate","REUSE","NEW","DETAIL"):
        keys=[k for k in rows if label=="all" or label==forms[k]["form"] or label=="determinate" and aud[k]["reference_quality"]=="determinate"]
        arms={}
        for arm in ("roles/aligned","bare/aligned","roles/donor","bare/donor"):
            outs=[data["rows"][k]["arms"][arm] for k in keys]
            arms[arm]=dict(grades=dict(Counter(labels[joins[k][arm]] for k in keys)),reads=sum(t["read"] for t in outs),mean_ms=mean(t["ms"] for t in outs))
        diffs={}
        for name,terms in {"bare_minus_roles_aligned":[("bare/aligned",1),("roles/aligned",-1)],"bare_minus_roles_donor":[("bare/donor",1),("roles/donor",-1)],"aligned_minus_donor_roles":[("roles/aligned",1),("roles/donor",-1)],"aligned_minus_donor_bare":[("bare/aligned",1),("bare/donor",-1)],"interaction":[("bare/aligned",1),("roles/aligned",-1),("bare/donor",-1),("roles/donor",1)]}.items():
            groups=defaultdict(list)
            for k in keys:groups[plan[k]["cluster"]].append(sum(weight*(labels[joins[k][a]]=="full") for a,weight in terms))
            sums=np.array([sum(v) for v in groups.values()]);ns=np.array([len(v) for v in groups.values()])
            ix=np.random.default_rng(2026).integers(0,len(ns),(10000,len(ns)))
            delta=sums[ix].sum(axis=1)/ns[ix].sum(axis=1)
            diffs[name]=dict(n=len(keys),clusters=len(ns),mean=float(sums.sum()/ns.sum()),ci=np.quantile(delta,[.025,.975]).tolist(),changes=dict(Counter(str(x) for vals in groups.values() for x in vals)))
        results[label]=dict(n=len(keys),arms=arms,differences=diffs)
    write_fixed(D/"results.json",dict(inputs={p.name:digest(p) for p in (D/"qwen.json",D/"review.csv",D/"blind.json",R/"observer_audit.json")},groups=results,items=joins))
if __name__=="__main__":run(sys.argv[1])
