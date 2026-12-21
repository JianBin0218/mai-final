"""Fit class-specific linear decoders and score individual recordings.

The saved weight matrices use a flat [four slots, hidden dimension] input.
Prediction for class j is weight[j] @ latent.flatten() + bias[j] > 0.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("final_event_k4")
TRANSFER = ROOT / "query_transfer"
OUT = TRANSFER / "single_clip"
SEEDS = (17, 23, 41)


def archive(seed, split, items):
    f = np.load(OUT / str(seed) / f"{split}.npz", allow_pickle=False)
    recorded = ROOT if seed == 17 else ROOT / f"seed-{seed}"
    expected_sha = json.loads((recorded / "run.json").read_text())["train"]["question"][
        "checkpoint_sha256"
    ]
    assert str(f["checkpoint"]) == expected_sha
    assert list(f["paths"]) == [c["path"] for c in items]
    expected = [c.get("stems") or [q["stem"] for q in c["questions"]] for c in items]
    assert np.array_equal(f["stems"], expected)
    return f


def fit_ridge(x, y):
    center = x.mean(0)
    centered = x - center
    gram = centered @ centered.T
    penalty = 0.1 * gram.trace() / len(x)
    dual = np.linalg.solve(gram + np.eye(len(x)) * penalty, y - y.mean())
    w = (centered.T @ dual).astype("float32")
    return w, float(y.mean() - center @ w)


def fit(seed, train):
    with archive(seed, "train", train) as f, archive(17, "train", train) as p:
        checkpoint = f["checkpoint"]
        states = f["latent"].reshape(len(train), 4, -1)
        pooled = p["pool"].reshape(len(train), -1)
    arrays = fit_bank(seed, train, states, pooled, checkpoint)
    save_bank(OUT / str(seed) / "decoder.npz", arrays)
    return arrays


def fit_bank(seed, train, states, pooled, checkpoint):
    refs = defaultdict(list)
    for i, c in enumerate(train):
        for t, q in enumerate(c["questions"]):
            for w in (2, 3) if t < 2 else (0, 1):
                refs[q["stem"]].append((i, w, q["yes"]))
    weights = defaultdict(list)
    bias = defaultdict(list)
    labels = sorted(refs)
    for name in labels:
        ix, writers, present = map(np.asarray, zip(*refs[name]))
        y = 2 * present.astype(float) - 1
        assert np.mean(y) == 0
        x = states[ix, writers]
        for method, features in (("ridge", x), ("pool", pooled[ix])):
            w, b = fit_ridge(features, y)
            weights[method].append(w)
            bias[method].append(b)
        # Every matched pair differs at the target slot only.
        pairs = defaultdict(dict)
        for v, i, w, yes in zip(x, ix, writers, present):
            c = train[i]
            opposite_source = c["slots"][int(w >= 2)]
            pairs[c["group"], int(w), opposite_source][bool(yes)] = v
        assert all(set(pair) == {False, True} for pair in pairs.values())
        differences = np.stack([pair[True] - pair[False] for pair in pairs.values()])
        direction = (
            differences
            / np.maximum(np.linalg.norm(differences, axis=1, keepdims=True), 1e-12)
        ).mean(0)
        direction /= max(np.linalg.norm(direction), 1e-12)
        weights["midpoint"].append(direction)
        bias["midpoint"].append(-x.mean(0) @ direction)
    arrays = dict(labels=np.array(labels), checkpoint=checkpoint, seed=np.array(seed))
    for method in weights:
        arrays[method] = np.stack(weights[method])
        arrays[method + "_bias"] = np.asarray(bias[method])
    return arrays


def save_bank(dst, arrays):
    with dst.with_suffix(".part").open("wb") as f:
        np.savez_compressed(f, **arrays)
    dst.with_suffix(".part").replace(dst)


def score_one(bank, kind, label, z):
    j = bank["labels"].tolist().index(label)
    return float(bank[kind][j] @ z.reshape(-1) + bank[kind + "_bias"][j])


def main():
    train = json.loads((ROOT / "clips.json").read_text())["train"]
    items = json.loads((TRANSFER / "manifest.json").read_text())
    for seed in SEEDS:
        bank = fit(seed, train)
        output = []
        for domain, clips in items.items():
            with archive(seed, domain, clips) as f, archive(17, domain, clips) as p:
                states, pooled = f["latent"], p["pool"]
            with (
                TRANSFER / "results" / str(seed) / f"{domain}-targeted.csv"
            ).open() as f:
                native = {
                    (r["path"], int(r["target"]), int(r["layout"])): int(r["pred_yes"])
                    for r in csv.DictReader(f)
                    if r["mode"] == "redirect"
                }
            for i, c in enumerate(clips):
                for t, stem in enumerate(c["stems"]):
                    if stem not in bank["labels"]:
                        continue
                    z = states[i, 1 - t]
                    row = dict(
                        seed=seed,
                        domain=domain,
                        group=c["group"],
                        clip=c["path"],
                        target=c["names"][t],
                        truth=c["bits"][t],
                        writer_truth=c["bits"][1 - t],
                    )
                    for method in ("ridge", "midpoint", "pool"):
                        row[method] = score_one(
                            bank, method, stem, pooled[i] if method == "pool" else z
                        )
                    row["native_yes_fraction"] = np.mean(
                        [native[c["path"], t, o] for o in (0, 1)]
                    )
                    # Conditional training prior is exactly balanced by construction within each
                    # writer stem/truth cell (equally weighted clips). Yes-on-tie predicts yes.
                    row["nuisance_yes"] = 1
                    output.append(row)
        path = OUT / str(seed) / "single_predictions.csv"
        with path.with_suffix(".part").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=output[0])
            w.writeheader()
            w.writerows(output)
        path.with_suffix(".part").replace(path)


if __name__ == "__main__":
    main()
