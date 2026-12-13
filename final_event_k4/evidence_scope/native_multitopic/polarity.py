import csv,sys
from collections import Counter
import numpy as np
from study import D,R,read,digest,write_fixed
def run(cmd):
    full=read(D/"results.json");bank=read(D/"blind.json")["items"];plan=read(D/"frozen.json")["plan"];cases=read(R/"frozen.json")["cases"]
    with (D/"polar_targets.csv").open() as f:all_forms={r["key"]:r for r in csv.DictReader(f)}
    assert full["items"].keys()==all_forms.keys()==plan.keys()
    included={k:r["meaning"] for k,r in all_forms.items() if r["meaning"]};audit=read(R/"observer_audit.json")["rows"]
    assert all(audit[k]["reference_quality"]=="determinate" for k in included)
    links={k:full["items"][k] for k in included}
    ids={i for row in links.values() for i in row.values()}
    if cmd=="open":
        for i in sorted(ids):
            p=bank[i];print(i,p["question"],"|",p["answer"])
        return
    with (D/"polar_review.csv").open() as f:review=list(csv.DictReader(f))
    labels={r["id"]:r["meaning"] for r in review};assert labels.keys()==ids and len(ids)==len(review)
    assert set(labels.values())<={"yes","no","unclear"}
    with (D/"review.csv").open() as f:whole={r["id"]:r["grade"] for r in csv.DictReader(f)}
    arms=("roles/aligned","bare/aligned","roles/donor","bare/donor");tables={}
    for scope in ("all","source_yes","source_no","any_sound"):
        keys=[k for k in included if scope=="all" or scope=="source_"+included[k] or scope=="any_sound" and all_forms[k]["reason"]=="any sound"]
        groups={}
        for a in arms:
            obs=[(included[k],labels[links[k][a]],whole[links[k][a]]) for k in keys]
            groups[a]=dict(n=len(keys),hits=sum(x==y for x,y,z in obs),exact=sum(z=="full" for x,y,z in obs),unsettled=sum(y=="unclear" for x,y,z in obs),
                semantic_only=sum(x==y and z!="full" for x,y,z in obs),full_only=sum(x!=y and z=="full" for x,y,z in obs))
        contrasts={}
        for sound in ("aligned","donor"):
            ds={}
            for k in keys:
                change=int(included[k]==labels[links[k]["bare/"+sound]])-int(included[k]==labels[links[k]["roles/"+sound]])
                ds.setdefault(plan[k]["cluster"],[]).append(change)
            sums=np.array([sum(v) for v in ds.values()]);ns=np.array([len(v) for v in ds.values()])
            ix=np.random.default_rng(2026).integers(0,len(ns),(10000,len(ns)));flat=[x for vals in ds.values() for x in vals]
            contrasts[sound]=dict(gains=flat.count(1),losses=flat.count(-1),interval=np.quantile(sums[ix].sum(1)/ns[ix].sum(1),[.025,.975]).tolist())
        tables[scope]=dict(arms=groups,bare_minus_roles=contrasts)
    write_fixed(D/"polar_results.json",dict(files={p.name:digest(p) for p in (D/"POLARITY.md",D/"polar_targets.csv",D/"polar_review.csv",D/"results.json",D/"polarity.py")},groups=tables,items=links))
if __name__=="__main__":run(sys.argv[1])
