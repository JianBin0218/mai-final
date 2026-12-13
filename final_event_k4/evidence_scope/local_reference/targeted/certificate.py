import os,sys,time
from pathlib import Path
D=Path(__file__).resolve().parent
E=D.parents[1]
sys.path.insert(0,str(E))
from trace_cost import digest,read
from shared_gate import write_fixed
from structured_rater import Reviewer
from witness import format_case
import torch

def seal():
    files=(D/"CERTIFICATE.md",D/"prospective.json",D/"route.json",D/"packets.json",D/"reuse_support.json",E/"structured_rater.py",E/"grade.py",E/"judge_weights.json",Path(__file__))
    write_fixed(D/"certificate_seal.json",{str(f):digest(f) for f in files})
    return digest(D/"certificate_seal.json")
def run():
    stamp=seal();assert torch.cuda.device_count()==1 and len(os.sched_getaffinity(0))<=4
    net=Reviewer();w=[dict(question="Was music audible?",answer="Yes, there was music.")]
    net.assess([format_case(w,"Was there music?")],[w])
    prior=read(D/"route.json")["rows"];rows={};folder=E.parent/"cache/evidence_scope/local_reference"/stamp
    folder.mkdir(exist_ok=True,parents=True)
    for k,t in sorted(read(D/"packets.json")["rows"].items()):
        p=folder/(k+".json");h=[dict(question=q,answer=a) for q,a in t[:-1]]
        if not p.exists():
            torch.cuda.synchronize();tic=time.perf_counter();v,=net.assess([format_case(h,t[-1][0])],[h]);torch.cuda.synchronize()
            cert=v["labels"];hit=bool(cert and cert["route"]=="REUSE")
            if hit:
                assert cert["quote_check"]["label"]=="yes" and cert["evidence"] and cert["answer"].strip()
                assert all(1<=a["row"]<=len(h) and a["quote"]==h[a["row"]-1]["answer"] for a in cert["evidence"])
            write_fixed(p,dict(key=k,stamp=stamp,ms=(time.perf_counter()-tic)*1000,raw=v,reuse=hit))
        r=read(p);assert r["key"]==k and r["stamp"]==stamp
        rows[k]=dict(**r,original=prior[k]["actions"]["fact"]["action"],review=prior[k]["label"])
    assert len(rows)==24
    write_fixed(D/"certificates.json",dict(stamp=stamp,rows=rows))
if __name__=="__main__":
    if sys.argv[1]=="seal":seal()
    else:run()
