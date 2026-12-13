"""Analyze matched audio/text and event/order differences clustered by original source triple."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT.parent / "third_model"


def main():
    pairs = json.loads((MANIFEST / "pairs.json").read_text())
    groups = json.loads((MANIFEST / "groups.json").read_text())
    records = list(csv.DictReader((ROOT / "predictions.csv").open()))
    by_pair = defaultdict(dict)
    margins = defaultdict(dict)
    for row in records:
        if row["condition"] == "swapped":
            continue
        i = int(row["pair"])
        side = int(row["clip_index"])
        assert row["target"] == "AB"[side] and row["task"] == pairs[i]["task"]
        assert np.isfinite(float(row["logit_B_minus_A"]))
        key = i, row["condition"]
        assert side not in by_pair[key]
        by_pair[key][side] = row["prediction"] == row["target"]
        margins[key][side] = float(row["logit_B_minus_A"])
    grouped = defaultdict(lambda: defaultdict(list))
    for i, pair in enumerate(pairs):
        for condition in ("audio", "text"):
            hits = by_pair[i, condition]
            assert set(hits) == {0, 1}
            k = (pair["task"], condition)
            g = grouped[k][pair["group"]]
            g.append([sum(hits.values()) / 2, int(all(hits.values()))])
    n = len(groups)
    draws = np.random.default_rng(20261208).integers(0, n, size=(10000, n))

    def interval(a):
        limits = np.quantile(a[draws].mean(axis=1), [.025, .975], axis=0).T
        return {name: dict(estimate=float(v), ci95=list(ci)) for name, v, ci in
                zip(("accuracy", "both_correct"), a.mean(axis=0), limits)}

    scores = {}
    summary = {}
    for key, gs in grouped.items():
        assert set(gs) == set(range(n)) and all(len(v) == 4 for v in gs.values())
        scores[key] = np.array([np.mean(gs[i], axis=0) for i in range(n)])
        name = "/".join(key)
        summary[name] = interval(scores[key])
        summary[name]["correct_trials"] = round(scores[key][:, 0].sum() * 8)
        summary[name]["correct_pairs"] = round(scores[key][:, 1].sum() * 4)
        # Each physical pair is scored in both answer layouts; require all four judgments correct.
        layout_robust = []
        for i in range(0, len(pairs), 2):
            if pairs[i]["task"] != key[0]:
                continue
            assert pairs[i]["clips"] == pairs[i+1]["clips"][::-1]
            layout_robust.append(all(all(by_pair[j, key[1]].values()) for j in (i, i+1)))
        summary[name]["correct_physical_pairs_both_layouts"] = sum(layout_robust)
        summary[name]["physical_pairs"] = len(layout_robust)
        # Side 1 has target B, side 0 has target A in either answer layout.
        shifts = [margins[i, key[1]][1] - margins[i, key[1]][0]
                  for i, p in enumerate(pairs) if p["task"] == key[0]]
        summary[name]["direction_correct"] = sum(s > 0 for s in shifts)
        summary[name]["direction_tied"] = sum(s == 0 for s in shifts)
    # Reuse the same physical order pair to ask if event identity stays correct under reversal.
    lookup = {}
    for i, pair in enumerate(pairs):
        for side, path in enumerate(pair["clips"]):
            for mode in ("audio", "text"):
                lookup[mode, pair["task"], pair["options"][0], path] = by_pair[i, mode][side]
    for mode in ("audio", "text"):
        complete = 0
        stable_event = 0
        count = 0
        for pair in pairs:
            if pair["task"] != "order":
                continue
            identity_ok = all(lookup[mode, "event", pair["options"][0], p] for p in pair["clips"])
            order_ok = all(lookup[mode, "order", pair["options"][0], p] for p in pair["clips"])
            complete += int(identity_ok and order_ok)
            stable_event += int(identity_ok)
            count += 1
        summary[mode + "_same_two_clips"] = dict(identity_correct_on_both=stable_event,
                                                  identity_and_order_correct_on_both=complete,
                                                  order_pairs_including_layouts=count)
    summary["exact_logit_ties"] = {mode: sum(float(r["logit_B_minus_A"]) == 0 for r in records
                                              if r["condition"] == mode) for mode in ("audio", "text")}
    summary["audio_event_minus_order"] = interval(scores["event", "audio"] - scores["order", "audio"])
    for task in ("event", "order"):
        summary[task + "_audio_minus_text"] = interval(scores[task, "audio"] - scores[task, "text"])
    (ROOT / "analysis.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
