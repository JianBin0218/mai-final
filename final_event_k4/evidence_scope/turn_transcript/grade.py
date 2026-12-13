from collections import Counter,defaultdict
from hashlib import sha256
import csv,json,sys
from pathlib import Path
from statistics import mean
import numpy as np
D=Path(__file__).resolve().parent
S=D.parent/"spoken_reference"
sys.path.insert(0,str(D.parent/"spoken_repairs"))
from intake_meetings import read,sha,fixed

def gather():
    a=read(D/"archives.json");assert a["stamp"]==sha(D/"frozen.json")
    manual=read(S/"transfer_blind.json")
    routes=read(S/"transfer_results.json")["rows"];assert routes.keys()==a["rows"].keys()
    bank={};links={}
    for k,route in routes.items():
        links[k]={}
        for arm,r in a["rows"][k].items():
            gold=manual[route["conditions"][arm]["id"]]
            pkt=dict(question=gold["question"],target=gold["target"],reply=r["text"])
            i=sha256(json.dumps(pkt,sort_keys=True).encode()).hexdigest()
            assert bank.setdefault(i,pkt)==pkt
            links[k][arm]=i
    return bank,links,a["rows"],routes

def grade(mode):
    bank,links,archives,routes=gather()
    with (S/"transfer_grades.csv").open() as f: mgrade={r["key"]:r["verdict"] for r in csv.DictReader(f)}
    old={sha256(json.dumps(p,sort_keys=True).encode()).hexdigest():mgrade[k] for k,p in read(S/"transfer_blind.json").items()}
    labels={k:g for k,g in old.items() if k in bank}
    if (D/"review.csv").exists():
        with (D/"review.csv").open() as f:
            for r in csv.DictReader(f):
                assert r["id"] in bank and r["id"] not in labels and r["grade"] in ("full","partial","wrong","abstain")
                labels[r["id"]]=r["grade"]
    if mode=="pack":
        fixed(D/"blind.json",dict(archive=sha(D/"archives.json"),packets={i:bank[i] for i in sorted(bank)}))
        for k in sorted(bank.keys()-labels.keys()):print(k,json.dumps(bank[k]))
        return
    assert mode in ("report","backbones") and labels.keys()==bank.keys() and read(D/"blind.json")["packets"]==bank
    pcm={}
    if mode=="backbones":
        assert read(S/"pcm_summary.json")["grade"]==sha(S/"pcm_grades.csv")
        sys.path.insert(0,str(S))
        from pcm_report import bank as pcm_bank
        _,pcm=pcm_bank()
        with (S/"pcm_grades.csv").open() as f:acoustic={r["key"]:r["verdict"] for r in csv.DictReader(f)}
    scopes={};trace={}
    for k,route in routes.items():
        trace[k]={}
        for policy in ("previous","actual","shifted","learned","surface"):
            arm=("actual" if route["route"][policy] else "previous") if policy in ("learned","surface") else policy
            arc=archives[k][arm];m=route["conditions"][arm]
            trace[k][policy]=dict(arm=arm,grade=labels[links[k][arm]],manual=mgrade[m["id"]],ms=arc["ms"],bytes=arc["text_bytes"],pcm_bytes=arc["pcm_bytes"],wait=m["wait"],capped=any(arc["lacks_terminal_eos"]),
                readers={name:acoustic[rows[k][arm]["id"]] for name,rows in pcm.items()})
    for scope in ("reference","repetition","all"):
        group=[k for k,r in routes.items() if scope=="all" or scope==r["kind"]];res={}
        for policy in next(iter(trace.values())):
            cells=[trace[k][policy] for k in group]
            result=dict(n=len(cells),grades=dict(Counter(c["grade"] for c in cells)),asked=sum(c["arm"]=="actual" for c in cells),
                mean_human_wait_s=mean(c["wait"] for c in cells),mean_write_ms=mean(c["ms"] for c in cells),mean_text_bytes=mean(c["bytes"] for c in cells),
                mean_pcm_bytes=mean(c["pcm_bytes"] for c in cells),capped=sum(c["capped"] for c in cells),paired={})
            for base in ("previous","actual","shifted","manual",*pcm):
                grouped=defaultdict(list)
                for k in group:
                    c=trace[k][policy];b=c["readers"][base] if base in pcm else c["manual"] if base=="manual" else trace[k][base]["grade"]
                    grouped[routes[k]["meeting"]].append(int(c["grade"]=="full")-int(b=="full"))
                ds=[d for v in grouped.values() for d in v];s=np.array([sum(v) for v in grouped.values()]);n=np.array([len(v) for v in grouped.values()])
                ix=np.random.default_rng(2026).integers(0,len(n),(10000,len(n)))
                result["paired"][base]=dict(wins=ds.count(1),losses=ds.count(-1),delta=mean(ds),ci=np.quantile(s[ix].sum(axis=1)/n[ix].sum(axis=1),[.025,.975]).tolist())
            res[policy]=result
        scopes[scope]=res
    fixed(D/(mode+".json"),dict(archive=sha(D/"archives.json"),review=sha(D/"review.csv"),pcm_grade=sha(S/"pcm_grades.csv") if pcm else None,rows=trace,groups=scopes))
if __name__=="__main__":grade(sys.argv[1])
