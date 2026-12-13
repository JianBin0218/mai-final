"""Source-polarity accounting for aligned, substituted and absent waveforms on identical questions."""
import sys
from collections import Counter,defaultdict
from itertools import combinations
from study import HERE,OUT,read,digest,write_fixed,build,MODELS,ARMS
from grade_packets import literal_bit
from summary import change


def run(model):
    seal=build();file=HERE/(model+".json");archive=read(file)
    assert archive["seal"]==digest(HERE/"frozen.json") and set(archive["rows"])==set(seal["rows"])
    original={r["key"]:r for r in read(OUT/"complete_source_audit.json")["rows"]}
    intent=read(OUT/model/"independent_outcomes.json")["cases"];rows={};groups=defaultdict(list)
    exact=0
    for k,record in archive["rows"].items():
        exact+=record["reproduces_original"]
        if not original[k]["uncomplicated"]:continue
        assert original[k]["meaning"] in ("yes","no");prop=original[k]["meaning"]=="yes"
        case=dict(pair=seal["rows"][k]["pair"],yes=prop,polarity={a:literal_bit(record["arms"][a]["answer"]) for a in ARMS})
        rows[k]=case
        tags=["all","source_"+original[k]["meaning"]]
        if intent[k]["first"]=="DETAIL" and intent[k]["second"]=="AUDIO/DETAIL":
            tags.extend(["detail","detail_read" if intent[k]["read"] else "detail_skipped"])
        if original[k]["stratum"]=="probability":tags.append("probability")
        for group in tags:groups[group].append(case)
    tables={}
    for g,cases in groups.items():
        arms={a:dict(hit=sum(r["polarity"][a]==r["yes"] for r in cases),
                 predictions=dict(Counter("yes" if r["polarity"][a]==1 else "no" if r["polarity"][a]==0 else "other" for r in cases))) for a in ARMS}
        contrasts={}
        for a,b in combinations(ARMS,2):
            def delta(r):return int(r["polarity"][a]==r["yes"])-int(r["polarity"][b]==r["yes"])
            contrasts[a+"-"+b]=dict(effect=change(cases,delta),gains=sum(delta(r)==1 for r in cases),losses=sum(delta(r)==-1 for r in cases),
                                      flips=sum(r["polarity"][a]!=r["polarity"][b] and None not in (r["polarity"][a],r["polarity"][b]) for r in cases))
        tables[g]=dict(n=len(cases),arms=arms,contrasts=contrasts)
    write_fixed(HERE/(model+"_literal_directions.json"),dict(archive=digest(file),source=digest(OUT/"complete_source_audit.json"),
        intent=digest(OUT/model/"independent_outcomes.json"),code=digest(HERE/"literal_directions.py"),
        replicated=exact,all_n=len(archive["rows"]),groups=tables,rows=rows))
    print(model,exact,len(archive["rows"]),[(k,v["n"],[v["arms"][a]["hit"] for a in ARMS]) for k,v in tables.items()])

if __name__=="__main__":
    for m in sys.argv[1:]:
        assert m in MODELS
        run(m)
