from collections import Counter,defaultdict
import json,sys
from statistics import mean
from topic_evidence import HERE,OUT,read,digest,write_fixed
from anchor_sensitivity import anchors


def run(model):
    coverage=read(HERE/"coverage.json")
    assert coverage["review"]==digest(HERE/"review.jsonl") and coverage["packets"]==digest(HERE/"packets.json")
    c=coverage["rows"];p=OUT/model
    linked=read(p/"independent_outcomes.json")
    assert c.keys()==linked["cases"].keys()
    for n,h in linked["inputs"].items():assert digest(p/n)==h
    ix={(r["key"],r["row"]):r for r in read(p/"grade_index.json")["rows"]}
    g={r["id"]:r for r in read(p/"grades.json")["scores"]}
    refs=anchors();cells=defaultdict(list)
    for src in map(json.loads,(p/"sessions.jsonl").read_text().splitlines()):
        k=src["key"]
        if k not in c:continue
        sub=c[k]; stratum=sub["stratum"];prior=refs.get(k)
        for i,r in enumerate(src["rows"]):
            if r["history"]!="human":continue
            full=g[ix[k,i]["answer"]]["label"]=="fully"
            action=r["action"]
            if r["arm"]=="fact":
                assert full==(linked["cases"][k]["route_grade"]=="fully") and (action=="read")==linked["cases"][k]["read"]
            refs_hit=(r["ref"]==prior["ref"] or prior["newer"].get(r["ref"])=="yes") if prior else None
            for time in ("before","including_question"):
                level=min(3,sub[time])
                for scope in ("all",stratum):
                    cells[scope,time,level,r["arm"],r["seed"]].append(dict(key=k,action=action,full=full,ref=refs_hit,
                                                        ms=r["ms"],encode=r["encoded"],chunks=src["chunks"]*r["encoded"]))
    rows=[]
    for (scope,time,level,arm,seed),vs in sorted(cells.items()):
        assert len(vs)==len({v["key"] for v in vs})
        rows.append(dict(scope=scope,when=time,level=level,arm=arm,seed=seed,n=len(vs),reads=sum(v["action"]=="read" for v in vs),
              encodes=sum(v["encode"] for v in vs),chunks=sum(v["chunks"] for v in vs),actions=dict(Counter(v["action"] for v in vs)),
              ms=mean(v["ms"] for v in vs),full=sum(v["full"] for v in vs),
              ref_n=sum(v["ref"] is not None for v in vs) if arm!="listen" else None,
              ref_hit=sum(v["ref"] is True for v in vs) if arm!="listen" else None,keys=sorted(v["key"] for v in vs)))
    write_fixed(HERE/(model+".json"),dict(coverage=digest(HERE/"coverage.json"),primary=digest(p/"independent_outcomes.json"),rows=rows))
    for r in rows:
        if r["scope"]=="all" and r["level"]==3 and r["when"]=="before" and r["seed"]==17:print(model,r["arm"],r["n"],r["reads"],r["full"],r["ref_hit"],r["ref_n"])


if __name__=="__main__":run(sys.argv[1])
