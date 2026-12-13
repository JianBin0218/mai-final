"""Seal transcript labels, then estimate sensitivity to the choice of transcript reviewer."""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from context_audit.audit import build, HERE, MODELS, LABELS
from history_effect import paired_summary, report
from intake import OUT
from reliability import comparison
from shared_gate import write_fixed
from trace_cost import digest, read

LOCK = HERE / "review_locked.json"


def seal():
    bank, links, reviews, provenance = build()
    inventory = read(HERE / "inventory.json")
    assert inventory["links"] == links and set(bank) <= reviews.keys()
    rows = {}
    for packet in sorted(bank):
        p = provenance[packet]
        assert len(set(p.values())) == 1 and reviews[packet] in LABELS
        rows[packet] = dict(label=reviews[packet], provenance=p)
    assert len(rows) == inventory["unique"]
    per_source = {k:[reviews[links[m][k]] for m in MODELS] for k in links[MODELS[0]]}
    counts = {m:dict(Counter(reviews[p] for p in links[m].values())) for m in MODELS}
    write_fixed(LOCK, dict(inputs={f:digest(HERE/f) for f in ("inventory.json","additional.csv","PROTOCOL.md")},
                           links=links, packets=rows, model_counts=counts,
                           source_patterns=dict(Counter("/".join(v) for v in per_source.values())), model_order=list(MODELS)))
    print(counts)


def compare(model):
    review = read(LOCK)
    folder = OUT / model
    validity = read(folder / "context_validity.json")
    if not (folder / "history_effect.json").exists():
        report(model)
    outcomes = read(folder / "history_effect.json")
    assert outcomes["inputs"]["grades.json"] == validity["grades"] == digest(folder/"grades.json")
    assert outcomes["inputs"]["sessions.jsonl"] == validity["archive"] == digest(folder/"sessions.jsonl")
    mapping = review["links"][model]
    random, reusable = ({r["key"] for r in validity["reviews"][c]["rows"]} for c in ("random","reusable"))
    cases = {}
    for r in outcomes["rows"]:
        key = r["key"]
        v = validity["original_questions"][key]
        assert mapping[key] == v["id"] and r["context"] == v["context"]
        p = review["packets"][v["id"]]
        cases[key] = dict(**r, codex=p["label"], stable=v["both_orders_agree"], global_question=bool(v["global_property"]),
                          packet=v["id"], provenance=p["provenance"])
    assert cases.keys() == mapping.keys()
    groups = {"all":set(cases), "random15":random, "reusable25":reusable, "outside_panels":cases.keys()-(random|reusable)}
    for k,r in cases.items():
        tags = [r["route"], r["stratum"], "exact_global" if r["global_question"] else "other_wording"]
        tags += list(r["provenance"])
        if r["stable"]:
            tags.append("order_stable")
        for g in tags:
            groups.setdefault(g,set()).add(k)
    tables = {}
    for g,keys in groups.items():
        rs = [cases[k] for k in sorted(keys)]
        pairs = [(r["codex"],r["context"]) for r in rs]
        changes = {}
        for axis in ("unconditional","codex","context"):
            labels = ["all"] if axis == "unconditional" else sorted(LABELS)
            for label in labels:
                selected = [r for r in rs if label == "all" or r[axis] == label]
                changes[axis+"/"+label] = {metric:paired_summary(
                    [r for r in selected if r["human_"+metric] is not None], "human_"+metric, "native_"+metric)
                    for metric in ("semantic","binary")}
        tables[g] = dict(agreement=comparison(pairs,len(rs)), changes=changes)
    write_fixed(HERE/(model+".json"), dict(inputs=dict(review=digest(LOCK), validity=digest(folder/"context_validity.json"),
                paired_answers=digest(folder/"history_effect.json")), rows=cases, groups=tables))
    print(model, tables["all"]["agreement"])
    for k in ("unconditional/all","codex/compatible","context/compatible"):
        print(k,tables["all"]["changes"][k]["semantic"])


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal()
    else:
        compare(sys.argv[1])
