from collections import Counter
from hashlib import sha256
import csv,json
from statistics import mean
from screen import HERE,OUT,CACHE,digest,read,write_fixed


def audit():
    items=read(HERE/"frozen.json")["cases"];p=HERE/"reference_packets.json";f=HERE/"reference_review.csv"
    bank={v["id"]:v for v in read(p)};ref={r["packet"]:r for r in csv.DictReader(f.open())}
    assert ref.keys()==bank.keys() and len(ref)==len(read(p))
    affirmed=read(HERE/"affirmed.json");assert affirmed["review"]==digest(HERE/"affirmed_review.txt")
    assert affirmed["eligibility"]==digest(HERE/"eligibility.json")
    source=read(CACHE/"CAP.json");assert digest(CACHE/"CAP.json")==read(OUT/"intake.json")["sha256"]["CAP.json"]
    linked={}
    for k,v in items.items():
        d=source[v["release"]][v["turn"]]
        pkt=dict(history=v["history"],question=d["question"],reference=d["answer"]);i=sha256(json.dumps(pkt,sort_keys=True).encode()).hexdigest()
        assert all(bank[i][f]==t for f,t in pkt.items()) and v["question"]==d["question"]
        linked[k]=dict(affirmed=affirmed["rows"][k]["n"],**ref[i])
    assert len({r["packet"] for r in linked.values()})==len(bank)
    write_fixed(HERE/"observer_audit.json",dict(files={str(x.name):digest(x) for x in (p,f,HERE/"affirmed.json",HERE/"frozen.json",HERE/"REFERENCE.md")},
        rows=linked))
    return linked


def summarize():
    x=audit();r=read(HERE/"results.json");g=read(HERE/"graded.json")
    assert r["grades"]==digest(HERE/"graded.json")
    tables={}
    for m,rows in r["models"].items():
        merged={}
        for k,v in rows.items():
            a=x[k]
            for group,include in (("all",True),("three_affirmed",a["affirmed"]>=3),("fewer_affirmed",a["affirmed"]<3),
                                  ("both_reference_determinate",a["reference_quality"]=="determinate" and v["reference"]=="determinate"),
                                  ("both_reference_determinate_three_affirmed",a["reference_quality"]=="determinate" and v["reference"]=="determinate" and a["affirmed"]>=3)):
                if not include:continue
                merged.setdefault(group,[]).append(k)
        table={}
        for group,keys in merged.items():
            outcomes={}
            for method in rows[keys[0]]["results"]:
                records=[rows[k]["results"][method] for k in keys]
                base=[rows[k]["results"]["listen/17"] for k in keys]
                outcomes[method]=dict(n=len(keys),reads=sum(t["reads"] for t in records),full=sum(t["full"] for t in records),
                    gains=sum(t["full"]>b["full"] for t,b in zip(records,base)),losses=sum(t["full"]<b["full"] for t,b in zip(records,base)),
                    correct_actions=sum(t["decision"] for t in records),mean_ms=mean(t["ms"] for t in records))
            table[group]=dict(keys=sorted(keys),methods=outcomes)
        tables[m]=table
    write_fixed(HERE/"observer_results.json",dict(primary=digest(HERE/"results.json"),audit=digest(HERE/"observer_audit.json"),groups=tables))

if __name__=="__main__":
    import sys
    if sys.argv[1]=="audit":audit()
    else:summarize()
