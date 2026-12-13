from collections import Counter
from pathlib import Path
from statistics import mean
import sys
D=Path(__file__).resolve().parent
E=D.parents[1]
sys.path.insert(0,str(E))
from trace_cost import digest,read
from shared_gate import write_fixed

def run(mode):
    rows=read(D/"certificates.json")["rows"];targets=read(D/"reuse_support.json")["rows"];forms=read(D/"prospective.json")["rows"]
    assert set(rows)==set(forms)
    prior=[k for k,r in rows.items() if r["original"]=="reuse"];assert set(prior)==set(targets)
    counts={};per={}
    for k,r in rows.items():
        v=r["raw"];labels=v["labels"];decl=v.get("declared") or labels
        per[k]=dict(prior_action=r["original"],formal_route=labels["route"] if labels else None,proposed=decl["route"] if decl else None,accepted=bool(r["reuse"]),
            proposed_quote=decl.get("evidence",[]) if decl else [],ms=r["ms"])
    for group,use in (("all",list(rows)),("prior_unsupported",prior),("ambiguous_scope",[k for k,v in forms.items() if v["label"]=="ambiguous"])):
        counts[group]=dict(n=len(use),old_reuse=sum(rows[k]["original"]=="reuse" for k in use),accepted=sum(per[k]["accepted"] for k in use),
            strict_flags=sum(per[k]["formal_route"]=="UNCLEAR" for k in use),reads=sum(not per[k]["accepted"] for k in use),
            rejected_proposals=sum(per[k]["proposed"]=="REUSE" and not per[k]["accepted"] for k in use),mean_ms=mean(per[k]["ms"] for k in use))
    write_fixed(D/"certificate_target_results.json",dict(input=digest(D/"certificates.json"),old=digest(D/"reuse_support.json"),cases=per,groups=counts))
    if mode=="joint":
        f=E/"human_multitopic/results.json";rich=read(f)
        controls={}
        for m,rs in rich["models"].items():
            keys=[k for k,r in rs.items() if r["form"]=="REUSE"]
            controls[m]={}
            for arm in ("certificate/17","fact/17","topic/17","listen/17"):
                cells=[rs[k]["results"][arm] for k in keys]
                controls[m][arm]=dict(n=len(keys),reads=sum(c["reads"] for c in cells),full=sum(c["full"] for c in cells))
        write_fixed(D/"certificate_transfer_results.json",dict(target=digest(D/"certificate_target_results.json"),positive_panel=digest(f),groups=controls))
if __name__=="__main__":run(sys.argv[1])
