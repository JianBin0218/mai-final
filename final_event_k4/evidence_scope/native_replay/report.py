"""Grade native and archived replies identically, with the original complete-pair denominator."""
import csv,hashlib,json,sys
from collections import Counter,defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent
CROSS=HERE.parent/"natural_crossover"
sys.path.insert(0,str(CROSS))
from meaning import reviewed, LABELS,literal_bit, ci
from select_pairs import read,digest,fixed


def report(mode):
    archive=read(HERE/"qwen.json")
    assert archive["seal"]==digest(HERE/"frozen.json")
    earlier=read(CROSS/"meaning_qwen.json");labels=reviewed();assert all(labels[k]==v for k,v in earlier["labels"].items())
    bank={};links={};singles={};exact=[]
    for r in archive["rows"].values():
        pair=r["pair"];side=r["side"];single=len(r["arms"]["flat"]["blocks"])==1
        singles[pair,side]=single
        answers={a:v["answer"] for a,v in r["arms"].items()}|{"archived_"+a:v for a,v in r["archived"].items()}
        exact.append(dict(pair=pair,side=side,single_block=single,flat_exact=answers["flat"]==answers["archived_matched"]))
        for arm,ans in answers.items():
            packet=dict(question=r["question"],reply=ans)
            key=hashlib.sha256(json.dumps(packet,sort_keys=True).encode()).hexdigest()
            assert bank.setdefault(key,packet)==packet
            links[pair,side,arm]=key
    assert len(singles)==40 and len(links)==240
    own=HERE/"review.csv"
    if own.is_file():
        for row in csv.DictReader(own.open()):
            assert row["id"] in bank and row["polarity"] in LABELS
            assert labels.setdefault(row["id"],row["polarity"])==row["polarity"]
    pending=sorted(bank.keys()-labels.keys())
    if mode=="unreviewed":
        for k in pending:print(k,json.dumps(bank[k],ensure_ascii=False))
        return
    assert mode in ("raw","all")
    if mode=="all":assert not pending
    results={};comparisons={}
    for method in (("literal",) if mode=="raw" else ("literal","semantic")):
        values={k:literal_bit(bank[i]["reply"] if method=="literal" else LABELS[labels[i]]) for k,i in links.items()}
        pairs=sorted({k for k,_ in singles})
        for arm in sorted({a for k,s,a in links}):
            per={k:[values[k,s,arm] for s in (0,1)] for k in pairs}
            results[method+"/"+arm]=dict(n_pairs=len(pairs),positive_correct=sum(z[1]==1 for z in per.values()),
                    negative_correct=sum(z[0]==0 for z in per.values()),both_correct=sum(z==[0,1] for z in per.values()),
                    both_no=sum(z==[0,0] for z in per.values()),unclear=sum(z.count(None) for z in per.values()),by_pair=per)
        for a,b in (("flat","archived_matched"),("roles","flat"),("bare","roles"),("empty","bare"),("empty","archived_empty")):
            differences=[int(results[method+"/"+a]["by_pair"][k]==[0,1])-int(results[method+"/"+b]["by_pair"][k]==[0,1]) for k in pairs]
            comparisons[method+"/"+a+"-"+b]=dict(gains=differences.count(1),losses=differences.count(-1),delta=sum(differences)/len(pairs),
                                                    interval=list(map(float,ci({"pairs":differences}))))
    by_block={}
    for group in (False,True):
        cases=[r for r in exact if r["single_block"]==group]
        by_block[str(group)]={a:dict(n=len(cases),literal_correct=sum(literal_bit(bank[links[r["pair"],r["side"],a]]["reply"])==r["side"] for r in cases),
                    identical_to_archived=sum(links[r["pair"],r["side"],a]==links[r["pair"],r["side"],"archived_matched"] for r in cases))
                    for a in ("flat","roles","bare","archived_matched")}
    fixed(HERE/(mode+".json"),dict(archive=digest(HERE/"qwen.json"),results=results,paired=comparisons,by_block=by_block,
         flat_parity=exact,semantic_grades={i:labels[i] for i in bank} if mode=="all" else None))


if __name__=="__main__":report(sys.argv[1])
