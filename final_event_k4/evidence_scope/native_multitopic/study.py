import hashlib,json,sys
from pathlib import Path
D=Path(__file__).resolve().parent
E=D.parent
R=E/"human_multitopic"
sys.path.insert(0,str(E))
from intake import CACHE
from trace_cost import digest,read
from shared_gate import write_fixed

def freeze():
    rows=read(R/"frozen.json")["cases"]
    media={r["video"]:r for r in read(R/"media.json")["clips"]}
    seen={r["video"] for p in read(E/"natural_crossover/panel.json")["pairs"] for r in p["cases"]}
    assert len(rows)==len(media)==21 and not seen&set(media)
    assert set(media)=={r["video"] for r in rows.values()}
    keys=sorted(rows,key=lambda k:(media[rows[k]["video"]]["samples"],k))
    plan={}
    for n,start in enumerate(range(0,len(keys)-1,2)):
        ids=keys[start:] if start==len(keys)-3 else keys[start:start+2]
        for i,k in enumerate(ids):
            v=rows[k]["video"];donor=rows[ids[(i+1)%len(ids)]]["video"]
            assert v!=donor and media[v]["status"]=="decoded" and k not in plan
            plan[k]=dict(video=v,donor=donor,cluster=n)
    assert len(plan)==21 and {r["donor"] for r in plan.values()}==set(media)
    files=[R/i for i in ("frozen.json","media.json","observer_audit.json","eligibility.json")]+[D/i for i in ("PROTOCOL.md","study.py","reader.py","report.py")]+[E/"native_replay"/i for i in ("evaluate.py","frozen.json","all.json")]+[E/"acoustic.py",CACHE/"CAP.json"]
    write_fixed(D/"frozen.json",dict(files={str(p):digest(p) for p in files},plan=plan))
    return plan,rows,media

def hid(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
