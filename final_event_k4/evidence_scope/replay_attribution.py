"""Attribute latency and answer changes to matched skip/read decisions under the same prefix."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics

from component_contrasts import ci
from grade_packets import literal_bit
from intake import OUT

ARMS = ("fact", "topic", "frozen")


def matched(case, sample):
    index = {(v["history"], v["arm"], v["seed"]): (i, v) for i, v in enumerate(case["rows"])
             if v["history"] in ("human","native") and v["turn"] == sample["turn"]}
    for history in ("human","native"):
        bi, base = index[history, "listen", 17]
        assert base["action"] == "read" and base["encoded"]
        for arm in ARMS:
            for seed in ((17,23,41) if arm == "frozen" else (17,)):
                i, row = index[history, arm, seed]
                assert row["encoded"] == (row["action"] == "read")
                if arm == "fact" and row["action"] == "read":
                    assert row["acoustic_query"] == base["acoustic_query"]
                yield history, arm, seed, i, row, bi, base


def write(path, records):
    with path.open("w") as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def report(model):
    folder = OUT / model
    sessions = folder / "sessions.jsonl"
    assert hashlib.sha256(sessions.read_bytes()).hexdigest() == json.loads((folder / "audit.json").read_text())["prediction_sha256"]
    sample = {r["key"]: r for r in json.loads((OUT/"sample.json").read_text())["samples"] if r["split"]=="test"}
    reviewed = {r["key"]: r for r in json.loads((OUT/"complete_source_audit.json").read_text())["rows"]}
    index = {(r["key"],r["row"]):r for r in json.loads((folder/"grade_index.json").read_text())["rows"]}
    grades = {r["id"]:r["label"] for r in json.loads((folder/"grades.json").read_text())["scores"]}
    rows = []
    for line in sessions.open():
        case = json.loads(line)
        key = case["key"]
        if key not in reviewed:
            continue
        item, gold = sample[key], reviewed[key]
        for history, arm, seed, i, row, bi, base in matched(case, item):
            idx, bx = index[key,i], index[key,bi]
            assert idx["context"] == bx["context"] and idx["reference"] == bx["reference"]
            compatible = idx["context"] is None or grades[idx["context"]] == "compatible"
            factual = gold["route"] != "UNCLEAR" and grades[idx["reference"]] == "determinate"
            pair = dict(key=key,stratum=item["stratum"],history=history,arm=arm,seed=seed,
                        route=gold["route"],action=row["action"],compatible=int(compatible),
                        time_ms=row["ms"],listen_ms=base["ms"],saved_ms=base["ms"]-row["ms"],
                        identical_text=int(row["reply"] == base["reply"]))
            for endpoint, use, actual, baseline in (
                ("binary", gold["uncomplicated"], literal_bit(row["reply"]) == int(gold["meaning"]=="yes"),
                 literal_bit(base["reply"]) == int(gold["meaning"]=="yes")),
                ("semantic", factual, grades[idx["answer"]]=="fully", grades[bx["answer"]]=="fully")
            ):
                pair[endpoint] = int(actual) if use else None
                pair["listen_"+endpoint] = int(baseline) if use else None
            rows.append(pair)
    write(folder/"replay_attribution_cases.csv", rows)
    groups = defaultdict(list)
    for row in rows:
        routes = ("all",row["route"]) if row["history"]=="human" else ("all",)
        for action in ("all",row["action"]):
            for route in routes:
                for cohort in (("all","compatible") if row["compatible"] and row["history"]!="human" else ("all",)):
                    groups[row["history"],row["arm"],row["seed"],action,route,cohort].append(row)
    summaries = []
    for (history, arm, seed, action, route, cohort), members in sorted(groups.items()):
        assert len({r["key"] for r in members})==len(members)
        for endpoint in ("time_ms","binary","semantic"):
            eligible=[r for r in members if r[endpoint] is not None]
            if not eligible:
                continue
            contrasts=defaultdict(list)
            for r in eligible:
                contrasts[r["stratum"]].append(r["saved_ms"] if endpoint=="time_ms"
                                              else r[endpoint]-r["listen_"+endpoint])
            delta=statistics.mean(x for v in contrasts.values() for x in v)
            lo,hi=ci(contrasts)
            summaries.append(dict(history=history,arm=arm,seed=seed,action=action,route=route,
                         cohort=cohort,endpoint=endpoint,n=len(eligible),paired_mean=delta,lo=lo,hi=hi,
                         wins=sum(v>0 for g in contrasts.values() for v in g),
                         losses=sum(v<0 for g in contrasts.values() for v in g),
                         identical_text=sum(r["identical_text"] for r in eligible)))
    write(folder/"replay_attribution_summary.csv",summaries)
    print(model,len(rows),"matched same-prefix comparisons",flush=True)

