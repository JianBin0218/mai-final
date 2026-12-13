"""Paired evaluation of donor-free neutralization on the frozen FSD50K test set."""
import json
import sys
from pathlib import Path

import pandas as pd

BASE = Path("final_event_k4")
OUT = BASE / "axis_neutral"
sys.path.insert(0, str((BASE / "confirm").resolve()))
from stats import SEEDS, audit, ci, digest, units


def load(name, seed, items):
    folder = OUT / name
    path = folder / f"{seed}.csv"
    ref = BASE / "confirm" / name
    frozen = json.loads((ref / f"{seed}.json").read_text())
    source = BASE / "decision_axis" / name / str(seed) / "axis.pt"
    assert json.loads((folder / f"{seed}.json").read_text()) == dict(
        axis=digest(source), source=frozen["source"], protocol=digest(OUT / "protocol.txt"),
        scores=digest(path), manifest=digest(BASE / "confirm/manifest.json"), seed=seed)
    df = pd.read_csv(path, dtype={"id": "string"})
    audit(df, items, ["writer", "sham", "centered"], seed)
    original = pd.read_csv(ref / f"{seed}.csv", dtype={"id": "string"})
    keys = ["group", "id", "question", "layout"]
    ref_hashes = original.loc[original.arm == "writer"].set_index(keys)["hash"].sort_index()
    assert ref_hashes.equals(df[df.arm == "writer"].set_index(keys)["hash"].sort_index())
    return df


def summarize_arm(raw):
    frame = units(raw)
    follow = raw.loc[raw.question == "followup"].copy()
    follow["yes"] = (follow.B > follow.A) == follow.layout.astype(bool)
    follow["correct"] = follow.yes == follow.new
    follow["old_agreement"] = follow.yes == follow.old
    group = ["seed", "group"]
    for k in ["old_agreement", "yes"]:
        frame[k] = follow.groupby(group)[k].mean()
    for label, selected in (("conflict", follow.old != follow.new), ("concordant", follow.old == follow.new)):
        frame[label] = follow[selected].groupby(group).correct.mean()
    return frame


def main():
    items = json.loads((BASE / "confirm/manifest.json").read_text())["test"]
    summary = {}
    rows = []
    for name in ("dasheng", "qwen"):
        raw = pd.concat([load(name, seed, items) for seed in SEEDS])
        frames = {a: summarize_arm(df) for a, df in raw.groupby("arm")}
        for control in ("writer", "sham"):
            frames[f"centered_minus_{control}"] = frames["centered"] - frames[control]
        stats = {k: ci(frame) for k, frame in frames.items()}
        recovered = stats["centered"]["correct_followup"][1] > 0.5 and all(
            stats[f"centered_minus_{a}"]["correct_followup"][1] > 0 for a in ("sham", "writer"))
        summary[name] = dict(estimates=stats, recovered=bool(recovered),
                             practical=bool(recovered and stats["centered_minus_writer"]["correct_matched"][1] > -0.05))
        for k, frame in frames.items():
            for seed, row in frame.groupby("seed").mean().iterrows():
                rows.append(dict(model=name, arm=k, seed=seed, **row))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    pd.DataFrame(rows).to_csv(OUT / "by_seed.csv", index=False)


if __name__ == "__main__":
    main()
