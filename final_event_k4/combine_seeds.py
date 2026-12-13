"""Aggregate the same source groups across matched runs before resampling them."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze import ARMS, ROOT, analyze_run, interval

SEEDS = (17, 23, 41)
PRIMARY = "matched_pair_both_correct"

def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_json(path, value):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)

def main():
    inputs = json.loads((ROOT/"clips.json").read_text())
    keys = {(clip["path"], clip["group"], q["idx"], q["category"], order, int(q["yes"]))
            for clip in inputs["test"] for q in clip["questions"] for order in (0, 1)}
    reference = json.loads((ROOT/"run.json").read_text())
    schedules = set()
    groups_by_seed = []
    per_seed = {}
    for seed in SEEDS:
        directory = ROOT if seed == 17 else ROOT/f"seed-{seed}"
        run = json.loads((directory/"run.json").read_text())
        assert run["seed"] == seed and run["k"] == 4
        for field in ("model_revision", "trainable_parameters", "protocol_sha256", "clips_sha256", "gpu_index"):
            assert run[field] == reference[field]
        assert run["clips_sha256"] == checksum(ROOT/"clips.json")
        assert run["protocol_sha256"] == checksum(ROOT/"protocol.txt")
        schedules.add(run["schedule_sha256"])
        for arm in ARMS:
            if arm in run["train"]:
                assert run["train"][arm]["steps"] == 384
                assert run["train"][arm]["checkpoint_sha256"] == checksum(directory/f"{arm}.pt")
            with (directory/f"scores-{arm}.csv").open() as f:
                actual = {(r["path"], int(r["group"]), int(r["event"]), r["category"], int(r["order"]), int(r["yes"]))
                          for r in csv.DictReader(f) if r["condition"] == "matched"}
            assert actual == keys
        obj, groups = analyze_run(directory)
        if seed == 17:
            assert obj == json.loads((ROOT/"analysis.json").read_text())
        else:
            write_json(directory/"analysis.json", obj)
        groups_by_seed.append(groups)
        per_seed[seed] = obj
    assert len(schedules) == len(SEEDS)
    averages = {}
    # Same source group at index g across all seeds and arms.
    for arm in groups_by_seed[0]:
        averages[arm] = {metric: np.mean([d[arm][metric] for d in groups_by_seed],axis=0)
                         for metric in groups_by_seed[0][arm]}
    def contrast_rows(d):
        row = {}
        for arm in ARMS[:3]:
            row[f"{arm}_pair_pct"] = 100 * np.mean(d[arm][PRIMARY])
        gap = np.subtract(d["question"][PRIMARY], d["audio_only"][PRIMARY])
        ci = interval(gap)
        row.update(question_minus_audio_pp=100*ci["estimate"], ci95_low_pp=100*ci["ci95"][0],
                   ci95_high_pp=100*ci["ci95"][1])
        for metric in ("accuracy", "same_clip_all_four_correct"):
            for arm in ARMS[:3]:
                row[f"{arm}_{metric}_pct"] = 100*np.mean(d[arm][metric])
        return row
    rows = [dict(seed=seed,**contrast_rows(d)) for seed,d in zip(SEEDS, groups_by_seed)]
    gaps = np.array([r["question_minus_audio_pp"] for r in rows])
    overall = dict(seed="mean", **contrast_rows(averages))
    rows.append(overall)
    dst = ROOT/"three_seed_results.csv"
    with dst.with_suffix(".part").open("w",newline="") as f:
        writer=csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    dst.with_suffix(".part").replace(dst)
    summary = dict(primary="Fraction of matched pairs with both answers correct, averaged over both answer layouts.",
                   ci_method="Paired percentile bootstrap of 32 source groups (10000 resamples); mean across the three fixed seeds within each group before bootstrap. Training-seed variability is described separately.",
                   counts_per_seed_arm={"source_groups":32,"recordings":128,"pairs_including_layouts":512,"individual_answers":1024},
                   results=rows, gap_between_seed_sample_sd_pp=float(gaps.std(ddof=1)), gap_range_pp=[float(gaps.min()),float(gaps.max())],
                   mean_metrics={arm:{k:interval(v) for k,v in m.items()} for arm,m in averages.items()},
                   mean_contrasts={name:{k:interval(averages[a][k]-averages[b][k]) for k in (PRIMARY,"accuracy","same_clip_all_four_correct")}
                                   for name in per_seed[17]["contrasts"] for a,b in [name.split(" - ")]},
                   per_seed_all_arm_pair_counts={s:{a:p["metrics"][a][PRIMARY] for a in ARMS} for s,p in per_seed.items()},
                   verified_audio_only_reuse={s:p["blind_reuse"] for s,p in per_seed.items()})
    write_json(ROOT/"three_seed_summary.json", summary)
    print(dst.read_text())
    print("gap SD (pp)",summary["gap_between_seed_sample_sd_pp"])

if __name__=="__main__":
    main()
