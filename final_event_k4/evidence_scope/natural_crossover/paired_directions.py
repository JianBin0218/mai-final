"""Locate failures on the positive and negative recording, controlling the exact wording."""
from collections import Counter
from itertools import combinations
from statistics import mean
import sys

from meaning import MODELS, HERE, read, fixed, digest, packets, reviewed, ci, LABELS, literal_bit


def estimate(values):
    lo, hi = ci({"pairs": values})
    return dict(n_pairs=len(values), mean=mean(values), interval=[float(lo), float(hi)])


def run(models):
    assert len(set(models)) == len(models) and set(models) <= set(MODELS)
    labels = reviewed()
    panel = read(HERE/"panel.json")
    keys = sorted(p["id"] for p in panel["pairs"])
    kind = {p["id"]: p["kind"] for p in panel["pairs"]}
    rows = {}
    files = {}
    for model in models:
        _, archives = packets(model)
        path = HERE/f"meaning_{model}.json"
        audit = read(path)
        files[model] = digest(path)
        assert audit["files"][model+".json"] == digest(HERE/(model+".json"))
        for case in archives[model]:
            key = case["id"]
            for cell in case["rows"]:
                ident = cell["meaning_key"]
                assert labels[ident] == audit["labels"][ident]
                piece = (model, key, cell["arm"], cell["seed"], cell["audio"], cell["history"])
                assert piece not in rows
                rows[piece] = (literal_bit(LABELS[labels[ident]]), int(cell["encoded"]))
    groups = {"all": keys, **{k: [i for i in keys if kind[i] == k] for k in sorted(set(kind.values()))}}
    reports = []
    per_pair = {}
    for model in models:
        for arm in ("listen", "fact", "topic", "frozen"):
            for history in ("matched", "swapped", "empty"):
                if arm != "listen" and history == "empty":
                    continue
                seeds = (17, 23, 41) if arm == "frozen" else (17,)
                for key in keys:
                    results = []
                    for seed in seeds:
                        current = []
                        direct = []
                        reads = []
                        for side in (0, 1):
                            h = {"matched": side, "swapped": 1-side, "empty": -1}[history]
                            value, cost = rows[model, key, arm, seed, side, h]
                            baseline = rows[model, key, "listen", 17, side, h][0]
                            current.append(value)
                            direct.append(baseline)
                            reads.append(cost)
                        hit = current == [0, 1]
                        base = direct == [0, 1]
                        results.append(dict(positive_hit=int(current[1] == 1), negative_hit=int(current[0] == 0),
                                            both=int(hit), positive_unclear=int(current[1] is None), negative_unclear=int(current[0] is None),
                                            both_gained=int(hit and not base), both_lost=int(base and not hit),
                                            reads=sum(reads), positive_reads=reads[1], negative_reads=reads[0]))
                    per_pair[model,key,arm,history] = {k:mean(v[k] for v in results) for k in results[0]}
                for group, ids in groups.items():
                    values = [per_pair[model,k,arm,history] for k in ids]
                    reports.append(dict(model=model, arm=arm, history=history, group=group,
                                        metrics={name:estimate([v[name] for v in values]) for name in values[0]}))
    contrasts = []
    for a,b in combinations(models,2):
        for group, ids in groups.items():
            for history in ("matched", "swapped", "empty"):
                paired = [(per_pair[a,k,"listen",history],per_pair[b,k,"listen",history]) for k in ids]
                metrics = {}
                for name in ("positive_hit", "negative_hit", "both"):
                    counts = Counter((i[name],j[name]) for i,j in paired)
                    assert sum(counts.values()) == len(ids)
                    metrics[name] = dict(first_only=counts[1,0],second_only=counts[0,1],both=counts[1,1],neither=counts[0,0],
                                         first_minus_second=estimate([i[name]-j[name] for i,j in paired]))
                contrasts.append(dict(first=a,second=b,group=group,history=history,metrics=metrics))
    fixed(HERE/("directions_"+"_".join(models)+".json"), dict(files=files, panels=digest(HERE/"panel.json"),
          analysis=digest(HERE/"paired_directions.py"), reports=reports, paired_readers=contrasts))


if __name__ == "__main__":
    run(sys.argv[1:])
