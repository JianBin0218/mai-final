"""Pair certificate composition with observed direct replay on each recording and question."""
from collections import Counter,defaultdict
from statistics import mean
import csv,sys
from pack import HERE,OUT,packets,read,digest,write_fixed
sys.path.append(str(OUT/"order_control"))
from order_control.report import reply_key,cluster


def run():
    grades=packets(); bank=read(HERE/"review_packets.json")
    assert set(grades)==set(bank["packets"])
    filename=HERE/"outputs.json"; a=read(filename); spec=read(HERE/"manifest.json")
    assert bank["archive"]==digest(filename) and a["manifest"]==digest(HERE/"manifest.json")
    d=OUT/"order_control"; pairs=read(d/"language.json")["cases"]
    wording={z["id"]:z for z in pairs if z["questions"]}
    meanings={r["id"]:r["meaning"] for r in csv.DictReader((d/"reply_review.csv").open())}
    times={}; conditions=a["conditions"]
    for name,data in conditions.items():
        for group in data["runs"]:
            if name=="single":assert len(group["ids"])==1
            for uid in group["ids"]:times[name,uid]=group["elapsed_ms"]/len(group["ids"])
    panels={}; sources={}; natural={}; joined={}
    first=conditions["single"]["runs"][0]["ids"][0]
    stable={}
    for k,i in spec["links"].items():
        if i in conditions["single"]["rows"]:
            b,s=(conditions[n]["rows"][i] for n in ("batch","single"))
            stable[k]=dict(hit_stable=b["hit"]==s["hit"],answer_stable=(
                b["result"]["labels"]["answer"]==s["result"]["labels"]["answer"] if b["hit"] and s["hit"] else None),
                first_singleton=i==first)
    for m in ("qwen","dasheng","voxtral"):
        arch=d/m/"results.json"; records={r["id"]:r for r in read(arch)["records"]};sources[m]=digest(arch)
        assert records.keys()==wording.keys()
        for name,data in conditions.items():
            groups=defaultdict(dict)
            for pairid,r in records.items():
                item=wording[pairid]
                for branch,question in item["questions"].items():
                    key="order/"+pairid+"/"+branch;i=spec["links"][key]
                    assert spec["packets"][i]["question"]==question["text"]
                    hit=data["rows"][i]["hit"]
                    label=grades[bank["links"][key+"/"+name]] if hit else None
                    cliprows=[]
                    subset=[v for v in r["rows"] if v["kind"]==branch and v["seed"]==17 and v["arm"] in ("fact","listen")]
                    for clip in sorted({v["clip"] for v in subset}):
                        fs={v["arm"]:v for v in subset if v["clip"]==clip}
                        direct=fs["listen"]
                        assert direct["encoded"] and direct["acoustic_query"]==question["text"] and direct["truth"]==fs["fact"]["truth"]
                        inputs={arm:meanings[reply_key(item["history"],question["text"],v["reply"])[0]] for arm,v in fs.items()}
                        inputs["cert"]=label if hit else inputs["listen"]
                        truth=direct["truth"]
                        row=dict(clip=clip,truth=truth,meanings=inputs,
                            cert_read=int(not hit),fact_read=int(fs["fact"]["encoded"]),saved_direct_ms=direct["ms"] if hit else 0)
                        if truth is not None:
                            row["correct"]={method:int(x==("yes" if truth else "no")) for method,x in inputs.items()}
                        cliprows.append(row)
                    assert len(cliprows)==2
                    cell=dict(hit=int(hit),cert_read=mean(x["cert_read"] for x in cliprows),
                        fact_read=mean(x["fact_read"] for x in cliprows),listen_read=1,
                        amortized_gate_ms=times[name,i],saved_direct_ms=mean(x["saved_direct_ms"] for x in cliprows))
                    cell["additional_ms_vs_direct"]=cell["amortized_gate_ms"]-cell["saved_direct_ms"]
                    for arm in ("cert","fact","listen"):
                        cell[arm+"_clarify"]=mean(x["meanings"][arm]=="clarify" for x in cliprows)
                        if branch!="ambiguous":
                            cell[arm+"_both"]=int(all(x["correct"][arm] for x in cliprows))
                            cell[arm+"_per_clip"]=mean(x["correct"][arm] for x in cliprows)
                    if branch!="ambiguous":
                        for base in ("fact","listen"):cell["cert_minus_"+base+"_both"]=cell["cert_both"]-cell[base+"_both"]
                    groups[branch][pairid]=cell
                    joined["/".join((m,name,key))]=dict(clips=cliprows,measures=cell)
            panels[m+"/"+name]={b:{metric:cluster({k:v[metric] for k,v in rows.items()},records)
                       for metric in next(iter(rows.values()))} for b,rows in groups.items()}
    obs=read(OUT/"human_followups/replacement.json")["cases"]
    for name,data in conditions.items():
        for subset in ("all_available","detail"):
            counts=Counter(); breakdown=Counter(); examples={}
            for k,r in obs.items():
                key="human/"+k;i=spec["links"][key]
                if i not in data["rows"] or subset=="detail" and r["next_class"]!="detail":continue
                hit=data["rows"][i]["hit"];before=r["results"]["original"]["action"]
                counts["n"]+=1;counts["prior_reads"]+=before=="read";counts["certificate_reads"]+=not hit
                if hit:
                    score=grades[bank["links"][key+"/"+name]]
                    breakdown[score]+=1;examples[k]=score
            natural[name+"/"+subset]=dict(counts=dict(counts),source_relative_on_hits=dict(breakdown),hit_cases=examples)
    write_fixed(HERE/"results.json",dict(inputs=dict(archive=digest(filename),reader_outputs=sources,
        order_reviews=digest(d/"reply_review.csv"),reviewed_packets=digest(HERE/"review_packets.json"),
        human_archive=digest(OUT/"human_followups/replacement.json")),sealed_grades=grades,panels=panels,
        human=natural,paired_rows=joined,stability=stable,
        scope="Paired model-written order controls and human observed next turns are reported separately. Batch gate time per request is throughput. Singleton plus replay combines separately measured stages and excludes model startup."))
    print("Matched",len(joined),"model/branch/implementation rows")


if __name__=="__main__":run()
