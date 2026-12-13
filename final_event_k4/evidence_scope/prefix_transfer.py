"""Audit whether a published follow-up and its evidence survive replacement of earlier replies."""
import argparse
import csv
import json
from collections import Counter

from grade_packets import grade_key, literal_bit
from history_effect import paired_summary
from intake import CACHE, OUT
from trace_cost import digest, read, verify
from review import selected


def panel(model, cohort, available=False):
    probability=OUT/model/"probability_outcomes.json"
    if cohort=="random" and (not available or probability.exists()):
        manifest = read(probability)["checkpoints"]
    elif available or not (OUT/model/"sessions.jsonl").exists():
        manifest = None
        records = None
        media={r["video"]:r for r in read(OUT/"media_all.json")["clips"]}
        rollouts={r["key"] for r in selected("test")}
    else:
        archive = OUT / model / "sessions.jsonl"
        assert digest(archive) == read(OUT / model / "audit.json")["prediction_sha256"]
        records = {r["key"]:r for r in map(json.loads,archive.read_text().splitlines())}
        assert len(records)==432
        manifest = None
    stamp = digest(OUT / "frozen.json")
    sample = {r["key"]:r for r in read(OUT / "sample.json")["samples"] if r["split"] == "test"}
    labels = read(OUT / "complete_audit.json")["rows"]
    src = read(CACHE / "CAP.json")
    assert digest(CACHE / "CAP.json") == read(OUT / "intake.json")["sha256"]["CAP.json"]
    items = {}
    for row in labels:
        key = row["key"]
        s = sample[key]
        if row["domain"] != "AUDIO" or (s["stratum"] != "probability" if cohort=="random" else row["action"] != "REUSE"):
            continue
        path = CACHE.parent / "scores" / stamp / model / (key + ".json")
        if available and not path.exists():
            continue
        case = read(path)
        assert case["stamp"] == stamp and case["key"] == key
        if manifest is not None:
            assert digest(path) == manifest[key]
        elif records is None:
            verify(case,s,src[s["release_id"]],media[s["video"]],key in rollouts,stamp)
        else:
            assert case == records[key]
        n = s["turn"]
        dialogue = src[s["release_id"]]
        human = [[t["question"], t["answer"]] for t in dialogue[:n]]
        native = case["native_prefix"]
        assert [t[0] for t in human] == [t[0] for t in native]
        ident, packet = grade_key("context", original=human, actual=native, question=dialogue[n]["question"])
        assert ident not in items
        items[ident] = (packet, key)
    if not available:
        assert len(items) == (15 if cohort == "random" else 25)
    return items


def main(model, cohort, operation, start, stop):
    items = panel(model, cohort, available=operation=="unreviewed")
    if operation in ("show","unreviewed"):
        seen=set()
        if operation=="unreviewed":
            with (OUT/"prefix_transfer_review.csv").open() as f:
                seen={r["id"] for r in csv.DictReader(f)}
        remaining=[k for k in sorted(items) if k[:16] not in seen]
        for ident in remaining[start:stop]:
            p, _ = items[ident]
            print(ident[:16], p["question"])
            for i, ((q, original), (_, actual)) in enumerate(zip(p["original"], p["actual"], strict=True), 1):
                print(i, q, "|", original, "|", actual)
        return
    with (OUT / "prefix_transfer_review.csv").open() as f:
        reviews = list(csv.DictReader(f))
    by_id = {r["id"]: r for r in reviews}
    assert len(by_id) == len(reviews)
    results = []
    for ident, (p, key) in items.items():
        r = by_id[ident[:16]]
        assert r["context"] in ("compatible", "incompatible", "unclear")
        assert r["prior"] in ("supported", "missing", "unresolved")
        evidence = [int(i) for i in r["rows"].split("+") if i]
        assert len(evidence)==len(set(evidence)) and all(1<=i<=len(p["actual"]) for i in evidence)
        assert bool(evidence) == (r["prior"]=="supported") and r["note"]
        results.append(dict(**r, source_key=key, context_packet=ident))
    labels={r["key"]:r for r in read(OUT / "complete_audit.json")["rows"]}
    tab=Counter((labels[r["source_key"]]["action"],r["context"],r["prior"]) for r in results)
    obj=dict(model=model, cohort=cohort, reviewer="Codex transcript review",
             counts=[dict(original=k[0],context=k[1],native_prior=k[2],n=v) for k,v in sorted(tab.items())],rows=results)
    path=OUT/model/("prefix_transfer_"+cohort+".json")
    if path.exists():
        assert read(path)==obj
    else:
        path.write_text(json.dumps(obj,indent=2)+"\n")
    print(obj["counts"])



def policy_results(model, cohort):
    audit = OUT / model / ("prefix_transfer_" + cohort + ".json")
    data = read(audit)
    stamp = digest(OUT / "frozen.json")
    meanings = {r["key"]: r for r in read(OUT / "complete_source_audit.json")["rows"]}
    items = panel(model, cohort)
    checked = {ident: key for ident, (_, key) in items.items()}
    annotated = {r["context_packet"]: r["source_key"] for r in data["rows"]}
    assert checked == annotated
    with (OUT/"prefix_alternative_evidence.csv").open() as f:
        alternatives=list(csv.DictReader(f))
    proof_sets={}
    for ident,(props,k) in items.items():
        extra=[]
        for alt in alternatives:
            if alt["id"]!=ident[:16]:continue
            turn=int(alt["rows"])
            assert 1<=turn<=len(props["actual"]) and props["actual"][turn-1][1]==alt["reply"]
            extra.append({turn})
        proof_sets[k]=extra
    rows = []
    paired_replay = []
    for review in data["rows"]:
        key = review["source_key"]
        case = read(CACHE.parent / "scores" / stamp / model / (key + ".json"))
        gold = meanings[key]
        replay = {r["history"]:r for r in case["rows"] if r["history"] in ("human","native") and r["arm"]=="listen"}
        a, b = replay["human"], replay["native"]
        assert a["acoustic_query"]==b["acoustic_query"] and a["action"]==b["action"]=="read"
        if gold["uncomplicated"] and review["context"]=="compatible":
            bit=int(gold["meaning"]=="yes")
            paired_replay.append(dict(key=key,stratum=gold["stratum"],human=literal_bit(a["reply"])==bit,
                                      native=literal_bit(b["reply"])==bit))
        evidence = {int(i) for i in review["rows"].split("+") if i}
        for r in case["rows"]:
            if r["history"] != "native":
                continue
            row = dict(source_key=key, arm=r["arm"], seed=r["seed"], action=r["action"],
                       source_context=review["context"], native_prior=review["prior"],
                       human_route=gold["route"], matches_primary_citation=None, sufficient_citation=None, source_polarity_hit=None)
            if review["prior"]=="supported":
                cited=set(r["facts"])
                row["matches_primary_citation"]=r["action"]=="reuse" and evidence<=cited
                row["sufficient_citation"]=r["action"]=="reuse" and any(proof<=cited for proof in [evidence,*proof_sets[key]])
            if gold["uncomplicated"] and review["context"]=="compatible":
                row["source_polarity_hit"]=literal_bit(r["reply"])==int(gold["meaning"]=="yes")
            rows.append(row)
    obj = dict(review_sha=digest(audit), stamp=stamp, rows=rows)
    paired_obj = dict(review_sha=digest(audit), replay_rows=paired_replay,
                      binary=paired_summary(paired_replay, "human", "native"))
    matched = OUT / model / ("prefix_replay_"+cohort+".json")
    if matched.exists():
        assert read(matched)==paired_obj
    else:
        matched.write_text(json.dumps(paired_obj, indent=2)+"\n")
    path = OUT / model / ("prefix_policies_" + cohort + ".json")
    if path.exists() and read(path)!=obj:
        # Accept precisely the original primary-proof-only format during migration.
        old_rows=[]
        for r in rows:
            old=r.copy()
            old["sufficient_citation"]=old.pop("matches_primary_citation")
            old_rows.append(old)
        assert read(path)==dict(obj,rows=old_rows)
    if not path.exists() or read(path)!=obj:
        tmp=path.with_suffix(".part");tmp.write_text(json.dumps(obj,indent=2)+"\n");tmp.replace(path)
    for arm in ("listen", "frozen", "topic", "fact"):
        rr = [r for r in rows if r["arm"]==arm and r["seed"]==17]
        print(arm, Counter((r["native_prior"], r["action"]) for r in rr),
              Counter(r["source_polarity_hit"] for r in rr))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",choices=("voxtral","qwen","dasheng"))
    p.add_argument("cohort",choices=("random","reusable"))
    p.add_argument("operation",choices=("show","unreviewed","report","policies"))
    p.add_argument("start",type=int,nargs="?",default=0)
    p.add_argument("stop",type=int,nargs="?",default=25)
    a=p.parse_args()
    if a.operation == "policies":
        policy_results(a.model,a.cohort)
    else:
        main(a.model,a.cohort,a.operation,a.start,a.stop)
