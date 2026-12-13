"""Score condition-hidden affected replies, then join ratings to the frozen policy choices."""
import csv
import sys
from collections import Counter

from study import D, S, MODELS, cases, digest, pid, read, write_fixed


def available_packets():
    bank = {}
    cases_by_id = cases()
    for model in MODELS:
        baseline = read(S / (model + ".json"))["results"]
        for item in baseline:
            source = cases_by_id[item["key"]]
            for cond, inputs in source["conditions"].items():
                if inputs["gate"]["action"] != "reuse":
                    continue
                arms = item["conditions"][cond]["arms"]
                for arm in ("listen", "fact"):
                    pack = dict(history=inputs["history"], question=source["question"],
                                reference=source["reference"], response=arms[arm]["reply"])
                    bank[pid(pack)] = pack
    for decoder in ("flan", *MODELS):
        path = D / (decoder + ".json")
        if not path.exists():
            continue
        for key, record in read(path)["rows"].items():
            source = cases_by_id[key]
            for cond, result in record.items():
                for ans in result["answers"].values():
                    pack = dict(history=source["conditions"][cond]["history"], question=source["question"],
                                reference=source["reference"], response=ans["reply"])
                    bank[pid(pack)] = pack
    return bank


def ratings():
    ledger = D / "affected_review.csv"
    if not ledger.exists():
        return {}
    with ledger.open() as stream:
        rows = list(csv.DictReader(stream))
    labels = {r["id"]: r["grade"] for r in rows}
    assert len(labels) == len(rows) and set(labels.values()) <= {"full", "partial", "conflict", "nonanswer"}
    return labels


def summarize(bank, labels):
    sealed = read(D / "affected_blind.json")
    assert bank == sealed["packets"] and bank.keys() == labels.keys()
    primary = read(D / "graded.json")
    assert primary["archives"] == sealed["archives"]
    table = {}
    for model, caseset in primary["links"].items():
        groups = {}
        for condition in ("intact", "witness", "control"):
            affected = [r[condition]["methods"] for r in caseset.values() if condition in r and r[condition]["hit"]]
            arms = {}
            for arm in ("direct", "deployed", "flan_cited", "flan_full", "native_cited", "native_full"):
                counts = Counter()
                for methods in affected:
                    key = methods[arm]["id"]
                    full = labels[key] == "full"
                    deployed = labels[methods["deployed"]["id"]] == "full"
                    phi = primary["scores"][key]["label"] == "fully"
                    counts.update(n=1, full=full, gained=full and not deployed,
                                  lost=deployed and not full, phi_only=phi and not full,
                                  codex_only=full and not phi)
                arms[arm] = dict(counts)
            groups[condition] = arms
        table[model] = groups
    write_fixed(D / "affected_review_results.json", dict(
        primary=digest(D / "graded.json"), review=digest(D / "affected_review.csv"), groups=table,
        unique=len(bank), unique_full_agreement=sum((labels[k]=="full") == (primary["scores"][k]["label"]=="fully") for k in bank)
    ))


if __name__ == "__main__":
    bank, labels = available_packets(), ratings()
    if sys.argv[1] == "report":
        summarize(bank, labels)
    else:
        import json
        for key in sorted(bank.keys() - labels.keys()):
            print(json.dumps(dict(id=key, **bank[key])))
