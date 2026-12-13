from collections import Counter
from statistics import mean
from evaluate import HERE,MODELS,SEEDS,inputs,digest,read,write_fixed
from component_contrasts import ci


def run():
    cases=inputs();ratings=read(HERE/"graded.json");assert ratings["seal"]==digest(HERE/"frozen.json")
    gold=read(HERE/"eligibility.json")["rows"]
    models={};groups={}
    for model in MODELS:
        path=HERE/(model+".json");assert digest(path)==ratings["archives"][model]
        rows=read(path)["cases"];report={}
        for k in cases:
            a=gold[k];case=rows[k];cert=ratings["certificates"][k]
            labels=cert["result"]["labels"];hit=bool(labels and labels["route"]=="REUSE")
            outputs={(r["arm"],r["seed"]):r for r in case["answers"]};direct=outputs["listen",17]
            outputs["certificate",17]=dict(action="reuse" if hit else "read",ref=labels["ref"] if labels else 0,
                facts=[e["row"] for e in labels["evidence"]] if hit else [],encoded=not hit,
                ms=cert["ms"]+(0 if hit else direct["ms"]),reply=labels["answer"] if hit else direct["reply"])
            links=ratings["links"][k];reference=ratings["scores"][links["reference"]]
            out={}
            for (arm,seed),r in outputs.items():
                grade=ratings["scores"][links["models"][model][arm+"/"+str(seed)]]
                assert r["encoded"]==(r["action"]=="read")
                desired={"REUSE":"reuse","DETAIL":"read","NEW":"read","UNCLEAR":"clarify"}[a["form"]]
                proof=set(a["proof"])<=set(r["facts"])
                out[arm+"/"+str(seed)]=dict(action=r["action"],grade=grade["label"],stable=grade["both_orders_agree"],
                    full=int(grade["label"]=="fully"),reads=int(r["action"]=="read"),encodes=int(r["encoded"]),
                    chunks=case["chunks"]*r["encoded"],ms=r["ms"],ref_hit=int(r["ref"] in a["anchors"]) if a["anchors"] and arm!="listen" else None,
                    decision=int(r["action"]==desired),reuse_and_covers_proof=int(r["action"]=="reuse" and proof) if a["form"]=="REUSE" else None)
            report[k]=dict(form=a["form"],topics=len(a["prior_topics"]),topic_turns=len({t["turn"] for t in a["prior_topics"]}),
                    reference=reference["label"],results=out)
        models[model]=report;summary={}
        for scope in ("all","determinate","REUSE","DETAIL","NEW","UNCLEAR","at_least_three_introduction_turns"):
            subset=[v for v in report.values() if scope=="all" or (scope=="determinate" and v["reference"]=="determinate")
                or scope==v["form"] or scope=="at_least_three_introduction_turns" and v["topic_turns"]>=3]
            summary[scope]={}
            for arm in ("listen","topic","fact","certificate","frozen"):
                seeds=SEEDS if arm=="frozen" else (17,)
                for seed in (*seeds,"mean") if arm=="frozen" else seeds:
                    use=seeds if seed=="mean" else (seed,)
                    estimates={}
                    for field in ("full","reads","encodes","chunks","decision","ref_hit","reuse_and_covers_proof","ms"):
                        vs=[];changes=[]
                        for r in subset:
                            vals=[r["results"][arm+"/"+str(s)][field] for s in use]
                            if vals[0] is None:continue
                            x=mean(vals);vs.append(x)
                            base=r["results"]["listen/17"][field]
                            if base is not None:changes.append(x-base)
                        estimates[field]=dict(n=len(vs),mean=mean(vs) if vs else None)
                        if changes:estimates[field].update(versus_direct=mean(changes),paired_interval=list(map(float,ci({"sources":changes}))))
                    summary[scope][arm+"/"+str(seed)]=estimates
        groups[model]=summary
    write_fixed(HERE/"results.json",dict(grades=digest(HERE/"graded.json"),media=digest(HERE/"media.json"),
        eligible=len([v for v in gold.values() if v["form"].isupper()]),decoded=len(cases),forms=dict(Counter(gold[k]["form"] for k in cases)),
        models=models,groups=groups,note="Measured cached or direct final-turn times. Strict pipeline combines a measured singleton check with the direct replay time on misses. First-answer encoding and writing are outside the final-turn timer. All rater and policy tests with overlapping sources use one recording per unit."))


if __name__=="__main__":run()
