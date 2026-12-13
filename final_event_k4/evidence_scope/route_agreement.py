"""Check whether the attribution of full-answer losses to missing evidence survives an independent reading."""
from collections import Counter, defaultdict
import hashlib
import sys
from component_contrasts import ci
from intake import OUT, CACHE
from review import selected
from shared_gate import write_fixed
from trace_cost import read, digest
from witness import format_case


def judgments(cohort):
    items = {s["key"]:s for s in read(OUT/"sample.json")["samples"] if s["split"]=="test" and
             (cohort=="all" or s["stratum"]=="probability")}
    paths = [OUT/f for f in ("structured_rater.py","grade.py","judge_weights.json","sample.json","witness.py")]
    stamp = hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()
    source = read(CACHE/"CAP.json")
    assert digest(CACHE/"CAP.json")==read(OUT/"intake.json")["sha256"]["CAP.json"]
    ratings = {}
    for k,s in items.items():
        p = CACHE.parent/"structured_rater"/stamp/(k+".json")
        r = read(p)
        series = source[s["release_id"]]
        text = format_case(series[:s["turn"]],series[s["turn"]]["question"])
        assert r["key"]==k and r["input_sha256"]==hashlib.sha256(text.encode()).hexdigest()
        ratings[k]=r
    if cohort=="all":
        published=read(OUT/"structured_test.json")
        assert published["source"]==stamp and {r["key"]:r for r in published["rows"]}==ratings
    assert len(items)==(432 if cohort=="all" else 144)
    return items, ratings, stamp


def joint_group(first, second):
    if not second:
        return "no_valid_second_certificate"
    if second["domain"]!="AUDIO":
        return "disagree_domain"
    if second["route"]==first["action"]:
        return "same_domain_and_route"
    if second["route"] in ("NEW","DETAIL") and first["action"] in ("NEW","DETAIL"):
        return "both_need_audio_disagree_topic"
    return "disagree_evidence_decision"


def stats(rows, model):
    diffs=defaultdict(list)
    for x in rows:
        diffs[x["stratum"]].append(x["full_delta"][model])
    if not rows:return dict(n=0)
    delta=[x["full_delta"][model] for x in rows]
    interval=list(map(float,ci(diffs)))
    return dict(n=len(rows), skips=sum(x["action"]=="reuse" for x in rows), gained=delta.count(1),lost=delta.count(-1),
                mean_delta=sum(delta)/len(delta),stratified_paired_interval=interval)


def report(cohort):
    items, ratings, stamp = judgments(cohort)
    first = {r["key"]:r for r in read(OUT/"complete_audit.json")["rows"]}
    changed = {};files={}
    for model in ("qwen","dasheng","voxtral"):
        path=OUT/model/"changed_reply_semantics.json"
        data=read(path); assert data["input_sha"]==digest(OUT/model/"sessions.jsonl")
        files[model]=digest(path)
        changed[model]={x["key"]:x for x in data["cases"]}
    rows=[]; population=Counter(); flagged=[]
    for k,s in items.items():
        a=first[k];r=ratings[k]; b=r["labels"]
        p1=a["domain"]+"/"+a["action"]
        p2=b["domain"]+"/"+b["route"] if b else "no_valid_certificate"
        population[p1,p2]+=1
        if a["domain"]!="AUDIO":continue
        refs={model:cases[k] for model,cases in changed.items()}
        change=refs["voxtral"]
        assert all(x["route"]==a["action"] and x["action"]==change["action"] for x in refs.values())
        x=dict(key=k,stratum=s["stratum"],first=a["action"],second=p2,declared=r["declared"]["route"],
               joint=joint_group(a,b),action=change["action"], full_delta={m:y["full_credit_change"] for m,y in refs.items()})
        rows.append(x)
        if b and b["domain"]=="AUDIO" and b["route"]=="UNCLEAR":
            flagged.append(k)
    bygroup={}
    groups={("joint",x["joint"]) for x in rows}|{("first",x["first"]) for x in rows}
    for field,value in sorted(groups):
        chosen=[x for x in rows if x[field]==value]
        bygroup[field+"/"+value]={m:stats(chosen,m) for m in changed}
    # Keep an exact agreement panel separate from the broader agreement that new audio is required.
    for a in ("REUSE","DETAIL","NEW","UNCLEAR"):
        chosen=[x for x in rows if x["first"]==a and x["second"]=="AUDIO/"+a]
        bygroup["exact/"+a]={m:stats(chosen,m) for m in changed}
    chosen=[x for x in rows if x["first"] in ("DETAIL","NEW") and x["second"] in ("AUDIO/DETAIL","AUDIO/NEW")]
    bygroup["both_require_new_evidence"]={m:stats(chosen,m) for m in changed}
    obj=dict(cohort=cohort,unit="One fixed human follow-up per recording. The evidence router has identical actions across readers. Full-answer change versus replay is from the separate Codex changed-answer review.", n=len(items),
        first=digest(OUT/"complete_audit.json"), structured=stamp, outcomes=files,
        published_sha=digest(OUT/"structured_test.json") if cohort=="all" else None,
        joint_labels=[dict(first=k[0],second=k[1],n=n) for k,n in sorted(population.items())],
        first_audio_n=len(rows), second_audio_n=sum(n for (_,b),n in population.items() if b.startswith("AUDIO/")),
        both_audio_unclear_by_second=flagged, groups=bygroup, cases=rows)
    write_fixed(OUT/("route_agreement_"+cohort+".json"),obj)
    for k in ("exact/DETAIL","both_require_new_evidence","exact/REUSE"):
        print(k,bygroup[k])


if __name__=="__main__":
    assert sys.argv[1] in ("probability","all")
    report(sys.argv[1])
