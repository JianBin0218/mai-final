from collections import Counter,defaultdict
from fractions import Fraction
from math import comb
import sys
from study import HERE,OUT,CACHE,MODELS,read,digest,write_fixed
from actions import binary

def distribution(deltas,k):
    c=Counter(deltas);p,n,z=c[1],c[-1],c[0];total=len(deltas)
    assert total==p+n+z and 0<=k<=total
    ways=Counter()
    for pos in range(max(0,k-n-z),min(k,p)+1):
        for neg in range(max(0,k-pos-z),min(k-pos,n)+1):
            ways[pos-neg]+=comb(p,pos)*comb(n,neg)*comb(z,k-pos-neg)
    assert sum(ways.values())==comb(total,k)
    return ways

def analyze(items,stratified):
    strata=defaultdict(list)
    for r in items:strata[(r["stratum"],r["binary"]) if stratified else 0].append(r)
    start=sum(r["text"] for r in items);obs=sum(r["aligned"] if r["read"] else r["text"] for r in items)
    weights={start:1};oracle=start;t_random=0.
    for block in strata.values():
        ds=[r["aligned"]-r["text"] for r in block];nread=sum(r["read"] for r in block)
        partial=distribution(ds,nread);ways=Counter()
        for l,v in weights.items():
            for z,w in partial.items():ways[l+z]+=w*v
        weights=ways;oracle+=sum(sorted(ds,reverse=True)[:nread])
        rate=nread/len(block)
        t_random+=sum(rate*r["ms_aligned"]+(1-rate)*r["ms_text"] for r in block)
    total=sum(weights.values());expected=sum(s*n for s,n in weights.items())/total
    assert max(weights)==oracle and weights[obs]>0
    def quantile(q):
        cum=0
        for z,n in sorted(weights.items()):
            cum+=n
            if cum*q.denominator>=total*q.numerator:return z
    return dict(n=len(items),strata=len(strata),reads=sum(r["read"] for r in items),audio=sum(r["aligned"] for r in items),text=start,
                selected=obs,original=sum(r["original"] for r in items) if all("original" in r for r in items) else None,
                expected_random=expected,excess=obs-expected,oracle=oracle,random_range=[quantile(Fraction(1,40)),quantile(Fraction(39,40))],
                random_at_least_observed=sum(n for z,n in weights.items() if z>=obs)/total,
                read_helped=sum(r["read"] and r["aligned"]>r["text"] for r in items),missed_help=sum(not r["read"] and r["aligned"]>r["text"] for r in items),
                read_hurt=sum(r["read"] and r["aligned"]<r["text"] for r in items),avoided_harm=sum(not r["read"] and r["aligned"]<r["text"] for r in items),
                reader_ms=sum(r["ms_aligned"] if r["read"] else r["ms_text"] for r in items)/len(items),expected_random_reader_ms=t_random/len(items))

def run(mode):
    assert mode in ("literal","full")
    seal=read(HERE/"frozen.json");src=read(CACHE/"CAP.json");assert digest(CACHE/"CAP.json")==seal["source"]
    ws=read(HERE/"report.json") if mode=="full" else None
    if ws:assert ws["grades"]==digest(HERE/"grades.json")
    cohorts={};files={};patterns=[]
    for m in MODELS:
        dep=OUT/m/"independent_outcomes.json";ph=read(dep);fp=HERE/(m+".json");archive=read(fp)
        lit=HERE/(m+"_literal_directions.json");bits=read(lit)
        assert bits["archive"]==digest(fp) and bits["intent"]==digest(dep)
        if ws:assert ws["linked_primary"][m]==digest(dep)
        rows={}
        patterns.append({k:v["read"] for k,v in ph["cases"].items()})
        for k,v in ph["cases"].items():
            meta=seal["rows"][k];q=src[meta["release"]][meta["turn"]]["question"];arms=archive["rows"][k]["arms"]
            row=dict(read=bool(v["read"]),stratum=meta["stratum"],binary=binary(q),ms_aligned=arms["aligned"]["ms"],ms_text=arms["text"]["ms"],detail=v["first"]=="DETAIL" and v["second"]=="AUDIO/DETAIL",determinate=v["reference"]=="determinate")
            if ws:
                r=ws["rows"][m][k]; assert r["route_read"]==row["read"] and r["replicated"]
                row.update(aligned=r["arms"]["aligned"]["full"],text=r["arms"]["text"]["full"],original=r["route_full"])
                if row["read"]:assert row["original"]==row["aligned"]
            else:
                if k not in bits["rows"]:continue
                b=bits["rows"][k];row.update({a:int(b["polarity"][a]==b["yes"]) for a in ("aligned","text")})
            rows[k]=row
        groups={}
        for g in ("all","determinate","detail","probability"):
            items=[r for r in rows.values() if g=="all" or (g=="probability" and r["stratum"]=="probability") or r.get(g)==True]
            groups[g]={name:analyze(items,cond) for name,cond in (("global",False),("matched",True))}
        files[m]=dict(native=digest(fp),outcomes=digest(dep),literal=digest(lit))
        cohorts[m]=groups
    assert patterns[0]==patterns[1]==patterns[2]
    write_fixed(HERE/("budget_"+mode+".json"),dict(protocol=digest(HERE/"READ_BUDGET.md"),script=digest(HERE/"read_budget.py"),
        full_archive=digest(HERE/"report.json") if ws else None,files=files,groups=cohorts))
    for m,g in cohorts.items():print(m,g["all"]["matched"])
if __name__=="__main__":run(sys.argv[1])
