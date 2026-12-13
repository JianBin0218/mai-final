from collections import Counter
from hashlib import sha256
import csv,json,sys
from screen import HERE,OUT,CACHE,read,digest,write_fixed
NATIVE=OUT/"native_multitopic"
MODELS=("qwen","dasheng","voxtral")

def ledger():
    labels={}
    for f in (HERE/"secondary_review.csv",NATIVE/"review.csv"):
        if not f.exists():continue
        for r in csv.DictReader(f.open()):
            val=r["grade"];assert val in ("full","partial","nonanswer","conflict")
            assert labels.setdefault(r["id"],val)==val
    return labels

def gather(final):
    frozen=read(HERE/"frozen.json");cases=frozen["cases"];source=read(CACHE/"CAP.json")
    assert digest(CACHE/"CAP.json")==read(OUT/"intake.json")["sha256"]["CAP.json"]
    bank={};links={};files={}
    def store(k,reply):
        r=cases[k];t=source[r["release"]][r["turn"]];assert r["question"]==t["question"]
        packet=dict(history=r["history"],question=r["question"],reference=t["answer"],answer=reply)
        key=sha256(json.dumps(packet,sort_keys=True).encode()).hexdigest()
        assert bank.setdefault(key,packet)==packet
        return key
    certpath=HERE/"graded.json"
    certs=read(certpath)["certificates"] if certpath.exists() else {}
    if final:assert set(certs)==set(cases)
    for m in MODELS:
        path=HERE/(m+".json")
        if not path.exists() and not final:continue
        a=read(path);assert a["seal"]==digest(HERE/"frozen.json") and a["cases"].keys()==cases.keys();files[m]=digest(path)
        links[m]={}
        for k,c in a["cases"].items():
            ids={r["arm"]+"/"+str(r["seed"]):store(k,r["reply"]) for r in c["answers"]}
            if certs:
                d=certs[k]["result"]["labels"]
                ids["certificate/17"]=store(k,d["answer"]) if d and d["route"]=="REUSE" else ids["listen/17"]
            links[m][k]=ids
    return bank,links,files

def run(mode):
    bank,links,files=gather(mode=="report");labels=ledger()
    if mode=="open":
        for k,p in sorted(bank.items()):
            if k not in labels:print(k,json.dumps(p))
        return
    assert mode=="report" and set(bank)<=labels.keys()
    scores=read(HERE/"results.json")["models"];audit=read(HERE/"observer_audit.json")["rows"]
    summary={};unique={}
    for m in MODELS:
        table={}
        for group in ("all","source_determinate","both_determinate","REUSE","DETAIL","NEW","three_affirmed"):
            keys=[k for k,v in scores[m].items() if group=="all" or group==v["form"] or group=="three_affirmed" and audit[k]["affirmed"]>=3
                  or group in ("source_determinate","both_determinate") and audit[k]["reference_quality"]=="determinate" and (group=="source_determinate" or v["reference"]=="determinate")]
            arms={}
            for arm in next(iter(links[m].values())):
                counts=Counter()
                for k in keys:
                    a=scores[m][k]["results"][arm];key=links[m][k][arm];grade=labels[key];val=int(grade=="full")
                    unique.setdefault(key,set()).add(a["full"])
                    counts["full"]+=val;counts["phi_full"]+=a["full"];counts["reads"]+=a["reads"]
                    counts["both"]+=val and a["full"];counts["codex_only"]+=val and not a["full"];counts["phi_only"]+=a["full"] and not val
                    baseline=int(labels[links[m][k]["listen/17"]]=="full");counts["gained_vs_direct"]+=val>baseline;counts["lost_vs_direct"]+=val<baseline
                arms[arm]=dict(n=len(keys),**counts)
            table[group]=arms
        summary[m]=table
    assert all(len(s)==1 for s in unique.values()) and set(unique)==set(bank)
    agree=Counter(str((int(labels[k]=="full"),int(next(iter(s))))) for k,s in unique.items())
    write_fixed(HERE/"secondary_results.json",dict(protocol=digest(HERE/"RATER.md"),results=digest(HERE/"results.json"),models=files,
        distinct=dict(agree),labels={k:labels[k] for k in sorted(bank)},links=links,groups=summary))
if __name__=="__main__":run(sys.argv[1])
