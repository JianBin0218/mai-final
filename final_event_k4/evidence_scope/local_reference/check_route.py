"""Audit deployed evidence and topic-only decisions on the already locked text-only panels."""
from collections import Counter
import sys
from pathlib import Path
from screen import HERE,OUT,read,digest,write_fixed
from actions import fact_action,decide
from fact_reader import FactReader
import torch
sys.path.insert(0,str((OUT.parent/'adaptive_route').resolve()))
from routing import Router

def run():
    torch.set_num_threads(2)
    seal=read(OUT/"frozen.json")
    assert all(digest(Path(p))==v for p,v in seal["files"].items())
    wp=OUT.parent/"adaptive_route/weights.json"
    routers={m:Router(read(wp),m) for m in ("qwen","voxtral","dasheng")}
    model=FactReader("cpu"); cfg=read(OUT/"settings.json")
    for d in (HERE,HERE/"targeted"):
        path=d/"prospective.json"; grades=read(path); packet=d/"packets.json"
        assert grades["packets"]==digest(packet) and grades["review"]==digest(d/"review.tsv")
        rows={};groups={}
        for k,ts in sorted(read(packet)["rows"].items()):
            h=ts[:-1];q=ts[-1][0];g=grades["rows"][k]
            raw=model.assess(h,q)
            actions={"fact":fact_action(raw,cfg,q)}
            for m,router in routers.items():
                actions["topic_"+m]=decide("topic",h,q,router,None,17,None,None)
            rows[k]=dict(label=g["label"],cited=g["turn"],actions=actions)
        for label in sorted({r["label"] for r in rows.values()}):
            rs=[r for r in rows.values() if r["label"]==label]
            groups[label]={}
            for name in rs[0]["actions"]:
                counts=Counter(r["actions"][name]["action"] for r in rs)
                groups[label][name]=dict(n=len(rs),actions=dict(counts),
                    exact_cited_row=sum(r["actions"][name]["ref"]==r["cited"] for r in rs) if label=="resolved" else None)
        write_fixed(d/"route.json",dict(prospective=digest(path),frozen=digest(OUT/"frozen.json"),settings=digest(OUT/"settings.json"),
            weights=digest(wp),code=digest(Path(__file__)),rows=rows,groups=groups,note="Reference matches use one prospectively cited turn. Other turns can refer to the same topic. Counts are decisions to read, with no measured audio inference or answer accuracy on these text-only panels."))
        print(d.name,groups,flush=True)
if __name__=="__main__":run()
