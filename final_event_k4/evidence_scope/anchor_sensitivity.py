"""Post-hoc sensitivity of reference-turn identification on existing human AVSD questions.

The original single anchor stays positive. Codex inspected all 35 newer exchanges on
32 recordings that match the original question-or-reply SOUND screen. Review packets
contained the annotated anchor exchange, the newer exchange and the human question.
A clear alternate grounds the requested person, event, contrast, or an audible instance
for a general presence check. A possible alternate only narrows or indirectly identifies
the target. This is reference identity, not permission to reuse the earlier answer.
The screen and original-anchor display favor the last-sound baseline in the alternate
audit. It is not an exhaustive reannotation. Original exact-turn results, the unfiltered
probability stratum, spurious links, and the separate pre-existing multi-anchor labels
on 80 disjoint recordings are reported separately. Policy outputs and target answers
were omitted from this added review; the reviewer knew earlier aggregate findings.
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from statistics import mean

from component_contrasts import ci
from grade_packets import literal_bit
from intake import CACHE, OUT, SOUND
from shared_gate import write_fixed
from trace_cost import SEEDS, digest, read


def anchors():
    labels = read(OUT / "complete_audit.json")["rows"]
    items = {r["key"]: r for r in read(OUT / "sample.json")["samples"] if r["split"] == "test"}
    assert digest(CACHE / "CAP.json") == read(OUT / "intake.json")["sha256"]["CAP.json"]
    dialogs = read(CACHE / "CAP.json")
    with (OUT / "newer_anchor_review.csv").open() as stream:
        reviews = list(csv.DictReader(stream))
    assigned = {(r["key"], int(r["row"])): r["verdict"] for r in reviews}
    assert len(assigned) == len(reviews)
    assert all(r["reason"] and r["verdict"] in {"yes", "possible", "no"} for r in reviews)
    sources = {}
    checked = set()
    for row in labels:
        key = row["key"]
        if row["domain"] != "AUDIO" or not row["ref"]:
            continue
        item = items[key]
        n = item["turn"]
        ref = row["ref"]
        hist = dialogs[item["release_id"]][:n]
        recent = [j for j, turn in enumerate(hist, 1)
                  if SOUND.search(turn["question"]) or SOUND.search(turn["answer"])]
        newer = {j: assigned[key,j] for j in recent if j > ref}
        checked.update((key,j) for j in newer)
        sources[key] = dict(ref=ref, last=n, cue=max(recent,default=0), gap=n-ref,
                            stratum=item["stratum"], route=row["action"], newer=newer)
    assert checked == assigned.keys()
    assert len(sources) == 162 and sum(bool(s["newer"]) for s in sources.values()) == 32
    return sources


def reference_scores(refs, source):
    canonical = source["ref"]
    return {name: mean(int(r == canonical or source["newer"].get(r) in tags) for r in refs)
            for name, tags in (("canonical", ()), ("clear", ("yes",)), ("inclusive", ("yes","possible")))}


def link_coverage(model, sources):
    folder = OUT / model
    archive = folder / "sessions.jsonl"
    assert digest(archive) == read(folder / "trace_audit.json")["sessions_sha256"]
    rows = {r["key"]:r for r in read(OUT/"complete_audit.json")["rows"] if r["domain"]=="AUDIO"}
    items = {r["key"]:r for r in read(OUT/"sample.json")["samples"] if r["split"]=="test"}
    dialogs = read(CACHE/"CAP.json")
    ranker = {r["key"]:r["observed"]["ref"] for r in read(OUT/"components_test.json")["rows"]}
    counts = defaultdict(Counter)
    for line in archive.read_text().splitlines():
        case = json.loads(line)
        k = case["key"]
        if k not in rows:
            continue
        s = items[k]
        hist = dialogs[s["release_id"]][:s["turn"]]
        latest = max((j for j,t in enumerate(hist,1) if SOUND.search(t["question"]) or SOUND.search(t["answer"])),default=0)
        ref = rows[k]["ref"]
        pos = ref>0
        assert pos == (k in sources)
        by = {(r["arm"],r["seed"]):r for r in case["rows"] if r["history"]=="human"}
        methods = dict(previous_turn=len(hist),last_sound_cue=latest,qnli_top=ranker[k],
                       fact=by["fact",17]["ref"],topic=by["topic",17]["ref"])
        for seed in SEEDS:
            methods[f"frozen{seed}"] = by["frozen",seed]["ref"]
        for method,pred in methods.items():
            for group in ("all",s["stratum"]):
                record=counts[group,method]
                if pos:
                    record["with_anchor"]+=1
                    record["linked_on_anchored"]+=int(pred!=0)
                    record["exact"]+=int(pred==ref)
                    record["clear"]+=int(pred==ref or sources[k]["newer"].get(pred)=="yes")
                else:
                    action=rows[k]["action"].lower()
                    record[action]+=1
                    record["linked_on_"+action]+=int(pred!=0)
    assert all(counts["all",m]["with_anchor"]==162 and counts["all",m]["new"]==23 and
               counts["all",m]["unclear"]==1 for m in methods)
    result=[dict(group=g,method=m,**c) for (g,m),c in sorted(counts.items())]
    write_fixed(folder/"reference_coverage.json",dict(model=model,archive=digest(archive),
                labels=digest(OUT/"complete_audit.json"),review=digest(OUT/"newer_anchor_review.csv"),
                retrieval=digest(OUT/"components_test.json"),rows=result))
    for r in result:
        if r["group"] in ("probability","all") and r["method"] in ("last_sound_cue","fact","qnli_top"):
            print(r)


def transfer():
    folder = OUT/"answer_support"
    samples = {r["key"]:r for r in read(folder/"sample.json")["cases"]}
    main_samples = read(OUT/"sample.json")["samples"]
    assert not {r["video"] for r in samples.values()} & {r["video"] for r in main_samples}
    inputs = read(folder/"sample.json")["inputs"]
    assert digest(CACHE/"CAP.json")==inputs[str(CACHE/"CAP.json")]
    dialogs = read(CACHE/"CAP.json")
    labels = {r["key"]:r for r in read(folder/"prefix_audit.json")["records"]}
    gates = {r["key"]:r for r in read(folder/"policy_test.json")["rows"]}
    assert set(samples)==set(labels)==set(gates)
    tallies = defaultdict(Counter)
    differences = defaultdict(lambda: defaultdict(list))
    for k,item in samples.items():
        label=labels[k]
        if label["domain"]!="audio":
            continue
        gold={int(j) for j in label["anchor"].split("|") if j!="0"}
        hist=dialogs[item["release"]][:item["turn"]]
        assert all(1<=j<=len(hist) for j in gold)
        latest=max((j for j,t in enumerate(hist,1) if SOUND.search(t["question"]) or SOUND.search(t["answer"])),default=0)
        fact=gates[k]["conditions"]["intact"]["methods"]["fact"]["ref"]
        if label["need"]!="unclear":
            for base,pred in (("fact",fact),("previous_turn",len(hist))):
                if gold:
                    differences["correct_on_anchored",base][item["group"]].append(int(latest in gold)-int(pred in gold))
                else:
                    differences["spurious_on_unanchored",base][item["group"]].append(int(latest!=0)-int(pred!=0))
        for m,pred in (("previous_turn",len(hist)),("last_sound_cue",latest),("fact",fact)):
            for g in ("all",item["group"]):
                c=tallies[g,m]
                if label["need"]=="unclear":
                    c["ambiguous"]+=1
                    c["linked_on_ambiguous"]+=int(pred!=0)
                elif gold:
                    c["with_anchor"]+=1
                    c["multiple_acceptable"]+=int(len(gold)>1)
                    c["linked_on_anchored"]+=int(pred!=0)
                    c["correct"]+=int(pred in gold)
                else:
                    c["no_anchor"]+=1
                    c["linked_on_unanchored"]+=int(pred!=0)
    result=[dict(group=g,method=m,**c) for (g,m),c in sorted(tallies.items())]
    assert all(sum(c[k] for k in ("ambiguous","with_anchor","no_anchor"))==75 for (g,_),c in tallies.items() if g=="all")
    write_fixed(folder/"reference_coverage.json",dict(inputs={name:digest(folder/name) for name in
                 ("sample.json","prefix_audit.json","policy_test.json")},source=digest(CACHE/"CAP.json"),rows=result))
    contrasts=[]
    for (metric,base),groups in sorted(differences.items()):
        vals=[v for cases in groups.values() for v in cases]
        lo,hi=ci(groups)
        contrasts.append(dict(metric=metric,method="last_sound_cue",base=base,n=len(vals),delta=mean(vals),
                              gains=vals.count(1),losses=vals.count(-1),lo=float(lo),hi=float(hi)))
    write_fixed(folder/"reference_paired.json",dict(input=digest(folder/"reference_coverage.json"),rows=contrasts))
    for row in result:
        if row["group"]=="all":print(row)
    for row in contrasts:print(row)


def cue_order():
    """Hold the candidate set and link coverage fixed to isolate the choice of latest mention."""
    folder=OUT/"answer_support"
    main={s["key"]:s for s in read(OUT/"sample.json")["samples"] if s["split"]=="test"}
    extra={s["key"]:s for s in read(folder/"sample.json")["cases"]}
    assert not {s["video"] for s in main.values()} & {s["video"] for s in extra.values()}
    labs={r["key"]:{r["ref"]} for r in read(OUT/"complete_audit.json")["rows"] if r["domain"]=="AUDIO" and r["ref"]}
    secondary={r["key"]:set(map(int,r["anchor"].split("|"))) for r in read(folder/"prefix_audit.json")["records"]
               if r["domain"]=="audio" and r["need"]!="unclear" and r["anchor"]!="0"}
    source=read(CACHE/"CAP.json")
    assert digest(CACHE/"CAP.json")==read(OUT/"intake.json")["sha256"]["CAP.json"]
    result={}
    for name,items,labels in (("canonical",main,labs),("additional_multi_anchor",extra,secondary)):
        rs=[]
        for k,gold in sorted(labels.items()):
            item=items[k]
            hist=source[item.get("release_id") or item["release"]][:item["turn"]]
            cues=[i for i,t in enumerate(hist,1) if SOUND.search(t["question"]) or SOUND.search(t["answer"])]
            rs.append(dict(key=k,group=item.get("stratum") or item["group"],cues=cues,targets=sorted(gold),
                           earliest=bool(cues and cues[0] in gold),latest=bool(cues and cues[-1] in gold),
                           random_expected=sum(j in gold for j in cues)/len(cues) if cues else 0.))
        out={}
        for label,group in (("all",rs),("two_plus",[r for r in rs if len(r["cues"])>=2])):
            diffs=[]
            for other in ("earliest","random_expected"):
                bins=defaultdict(list)
                for r in group:bins[r["group"]].append(r["latest"]-r[other])
                if bins:
                    lo,hi=ci(bins)
                    diffs.append(dict(other=other,delta=mean(v for vs in bins.values() for v in vs),
                                      lo=float(lo),hi=float(hi)))
            out[label]=dict(n=len(group),latest=sum(r["latest"] for r in group),
                            earliest=sum(r["earliest"] for r in group),random_expected=sum(r["random_expected"] for r in group),
                            latest_only=sum(r["latest"] and not r["earliest"] for r in group),
                            earliest_only=sum(r["earliest"] and not r["latest"] for r in group),paired=diffs)
        result[name]=dict(cases=rs,summary=out)
        print(name,out)
    assert len(result["canonical"]["cases"])==162 and len(result["additional_multi_anchor"]["cases"])==30
    write_fixed(OUT/"reference_cue_order.json",dict(files={str(p):digest(p) for p in (OUT/"sample.json",OUT/"complete_audit.json",
                folder/"sample.json",folder/"prefix_audit.json",CACHE/"CAP.json")},panels=result))


def main(model):
    sources = anchors()
    link_coverage(model, sources)
    folder = OUT / model
    archive = folder / "sessions.jsonl"
    assert digest(archive) == read(folder / "trace_audit.json")["sessions_sha256"]
    meanings = {r["key"]:r for r in read(OUT/"complete_source_audit.json")["rows"]}
    values = defaultdict(dict)
    for line in archive.read_text().splitlines():
        case = json.loads(line)
        key = case["key"]
        if key not in sources:
            continue
        s = sources[key]
        by = {(r["arm"],r["seed"]):r for r in case["rows"] if r["history"]=="human"}
        groups = ["all", s["route"], "adjacent" if s["gap"]==0 else "one_gap" if s["gap"]==1 else "two_plus_gaps"]
        if s["newer"]:
            groups.append("newer_cue")
        for method in ("previous_turn","last_sound_cue","fact","topic","frozen17","frozen23","frozen41","frozen_mean","listen"):
            if method in ("previous_turn","last_sound_cue"):
                score = reference_scores([s["last"] if method=="previous_turn" else s["cue"]],s)
            else:
                if method.startswith("frozen"):
                    seeds = SEEDS if method=="frozen_mean" else [int(method[6:])]
                    rows = [by["frozen",seed] for seed in seeds]
                else:
                    rows = [by[method,17]]
                score = reference_scores([r["ref"] for r in rows],s) if method!="listen" else {}
                score["read"] = mean(int(r["action"]=="read") for r in rows)
                score["ms"] = mean(r["ms"] for r in rows)
                m = meanings[key]
                if m["uncomplicated"]:
                    score["source_polarity"] = mean(int(literal_bit(r["reply"])==int(m["meaning"]=="yes")) for r in rows)
            for group in groups:
                for metric,v in score.items():
                    values[group,method,metric][key] = v

    summary=[]
    for (group,method,metric),vs in sorted(values.items()):
        base = "last_sound_cue" if metric in ("canonical","clear","inclusive") else "listen"
        bs = values[group,base,metric]
        assert vs.keys()==bs.keys()
        deltas = defaultdict(list)
        for k,v in vs.items():
            deltas[sources[k]["stratum"]].append(v-bs[k])
        lo,hi = ci(deltas)
        summary.append(dict(group=group,method=method,metric=metric,n=len(vs),total=sum(vs.values()),
                            mean=mean(vs.values()),baseline=base,delta=mean(vs[k]-bs[k] for k in vs),
                            lo=float(lo),hi=float(hi)))
    assert len(values["all","fact","canonical"])==len(sources)
    obj = dict(model=model,archive=digest(archive),labels=digest(OUT/"complete_audit.json"),
               reviews=digest(OUT/"newer_anchor_review.csv"),source=digest(CACHE/"CAP.json"),
               later_row_ratings=dict(Counter(v for s in sources.values() for v in s["newer"].values())),
               eligible_keys=sorted(sources),rows=summary)
    write_fixed(folder/"reference_sensitivity.json",obj)
    print(model, obj["later_row_ratings"])
    for row in summary:
        if row["group"] in ("all","newer_cue") and row["method"] in ("fact","last_sound_cue","frozen_mean","topic") and row["metric"] in ("canonical","clear","inclusive"):
            print(row["group"],row["method"],row["metric"],row["total"],row["n"])


if __name__ == "__main__":
    if sys.argv[1]=="order":
        cue_order()
    elif sys.argv[1]=="transfer":
        transfer()
    else:
        main(sys.argv[1])
