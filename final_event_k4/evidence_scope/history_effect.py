"""Within-video change when the prior replies alone are replaced before direct replay."""
from collections import defaultdict
import json

from component_contrasts import ci
from intake import OUT
from trace_cost import read, digest
from grade_packets import literal_bit


def paired_summary(rows, before, after):
    groups = defaultdict(list)
    for r in rows:
        groups[r["stratum"]].append(int(r[after])-int(r[before]))
    if not rows:
        return None
    lo, hi = ci(groups)
    return dict(n=len(rows), human=sum(r[before] for r in rows), native=sum(r[after] for r in rows),
                lost=sum(r[before] and not r[after] for r in rows),
                gained=sum(r[after] and not r[before] for r in rows), lo=float(lo), hi=float(hi))


def report(model):
    folder = OUT/model
    sources = {r["key"]:r for r in read(OUT/"complete_source_audit.json")["rows"]}
    sessions = folder/"sessions.jsonl"
    assert digest(sessions)==read(folder/"audit.json")["prediction_sha256"]
    scores = read(folder/"grades.json")
    assert digest(folder/"grade_input.jsonl")==scores["input_sha256"]
    by_id = {r["id"]:r["label"] for r in scores["scores"]}
    index = {(r["key"],r["row"]):r for r in read(folder/"grade_index.json")["rows"]}
    details = []
    for case in map(json.loads,sessions.read_text().splitlines()):
        k = case["key"]
        if k not in sources:
            continue
        g = sources[k]
        rows = {r["history"]:(i,r) for i,r in enumerate(case["rows"])
                if r["arm"]=="listen" and r["history"] in ("human","native")}
        hi,human = rows["human"]
        ni,native = rows["native"]
        assert human["action"]==native["action"]=="read" and human["encoded"] and native["encoded"]
        assert human["turn"]==native["turn"] and human["acoustic_query"]==native["acoustic_query"]
        hx, nx = index[k,hi], index[k,ni]
        assert hx["context"] is None and hx["reference"]==nx["reference"]
        context = by_id[nx["context"]] if nx["context"] else "compatible"
        pair = dict(key=k,stratum=g["stratum"],route=g["route"],context=context,
                    human_semantic=None,native_semantic=None,human_binary=None,native_binary=None)
        if g["uncomplicated"]:
            bit = int(g["meaning"]=="yes")
            for label,r in (("human",human),("native",native)):
                pair[label+"_binary"] = literal_bit(r["reply"])==bit
        if g["route"]!="UNCLEAR" and by_id[hx["reference"]]=="determinate":
            pair["human_semantic"] = by_id[hx["answer"]]=="fully"
            pair["native_semantic"] = by_id[nx["answer"]]=="fully"
        details.append(pair)
    assert len(sources)==len(details)==len({r["key"] for r in details})==186
    summaries = []
    for cohort in ("all_acoustic","random_acoustic"):
        cohort_rows=[r for r in details if cohort=="all_acoustic" or r["stratum"]=="probability"]
        for match in ("all","compatible","incompatible","unclear"):
            eligible=[r for r in cohort_rows if match=="all" or r["context"]==match]
            for measure in ("binary","semantic"):
                a,b="human_"+measure,"native_"+measure
                result=paired_summary([r for r in eligible if r[a] is not None],a,b)
                if result:
                    summaries.append(dict(cohort=cohort,context=match,measure=measure,eligible=len(eligible),**result))
    obj=dict(inputs={name:digest(folder/name) for name in ("sessions.jsonl","grade_index.json","grades.json")},
             labels_sha=digest(OUT/"complete_source_audit.json"),rows=details,summaries=summaries)
    path=folder/"history_effect.json"
    stage=path.with_suffix(".part");stage.write_text(json.dumps(obj,indent=2)+"\n");stage.replace(path)
    return summaries
