"""Post hoc checks on the original 64 quartets and the independent 80-quartet transfer test.

The original statistic S concerns ground truth. A reader's prediction for the writing
question is a separate measurement. No output from one call is fed into another.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from width_replay import HERE, K, MODELS, SEEDS, load_trial, read, sha
from measures import BITS, OTHER, W, pred
from rates import B, GROUP_SEED, FIT_SEED, resampling

D = K / "coupling"
SOURCE = 2026121202
RUN = 2026121203


def draws(n, first):
    def counts(seed, size):
        if first:
            return np.random.default_rng(seed).multinomial(size, [1 / size] * size, B)
        return resampling(size, seed)
    return counts(SOURCE if first else GROUP_SEED, n), counts(RUN if first else FIT_SEED, len(SEEDS))


def estimate(items, weights):
    cells = items.reshape(*items.shape[:2], -1).mean(-1)
    groups, fits = weights
    assert cells.shape == (groups.shape[1], fits.shape[1])
    sim = groups @ cells
    crossed = (sim * fits).sum(1) / cells.size
    regular = sim.mean(1) / len(cells)
    def limits(x):
        return (100 * np.percentile(x, [2.5, 97.5])).tolist()
    return dict(mean=float(cells.mean() * 100), source=limits(regular), crossed=limits(crossed))


def compare(core, weights):
    # [group, fit, mixture, first prompt, current prompt, layout, letter]
    assert core.shape[2:] == (4, 4, 4, 2, 2) and np.isfinite(core).all()
    answers = pred(core)
    own = answers[:, :, :, W, W]
    other = answers[:, :, :, W[:, None], OTHER]
    correct = own == BITS[None, None, :, :, None]
    same = other == own[..., None, :]
    swapped = other == own[..., None, ::-1]
    follows = other == BITS[None, None, :, :, None, None]
    def grids(v):
        return v.reshape(*v.shape[:3], 2, 2, 2, 2)
    f = grids(follows).all((4, 5))
    r = grids(~follows).all((4, 5))
    signed = f.astype(float) - r
    # A constant yes or no cannot account for agreement on all four comparisons
    # when the two original reads on the same sound have different predictions.
    differs = own[:, :, :, ::2] != own[:, :, :, 1::2]
    full = grids(same).all((4, 5)) & differs
    assert full.shape == differs.shape == signed.shape and signed.size * 4 == same.size
    return dict(S=estimate(signed, weights), original=estimate(correct, weights),
                agreement=estimate(same, weights), swapped=estimate(swapped, weights),
                identical=int(same.sum()), comparisons=same.size, grids=signed.size,
                distinct_original=int(differs.sum()), all_follow_original=int(full.sum()),
                agree_after_error=int((same & ~correct[..., None, :]).sum()),
                original_error_comparisons=int((~correct).sum()) * 2)


def first_questions(m, weights):
    folder = D / m / "test"
    proof = read(folder / "complete.json")
    assert proof["design"] == sha(D / "score_design.json") and proof["model"] == m
    manifest = read(D / "mixtures.json")["FSD"]
    raw = {k: [] for k in ("agree", "oppose", "balanced", "matched", "blind")}
    assert len(manifest) == 64
    for i, group in enumerate(manifest):
        path = folder / f"FSD-{i:02}.json.gz"
        assert sha(path) == proof["files"][path.name]
        data = json.loads(gzip.decompress(path.read_bytes()))
        assert (data["model"], data["design"], data["tag"], data["group"]) == (m, proof["design"], "FSD", i)
        assert [r["path"] for r in data["clips"]] == [r["path"] for r in group["clips"]]
        ids = [j for j, c in enumerate(group["clips"]) if c["timing"] == "seq"]
        assert np.array_equal([group["clips"][j]["bits"] for j in ids], BITS)
        for arm in raw:
            seq = [data["clips"][j]["policy"][arm] for j in ids]
            assert all([v["seed"] for v in row] == list(SEEDS) for row in seq)
            raw[arm].append([[v["core"] for v in row] for row in seq])
    out = {k: compare(np.asarray(v).swapaxes(1, 2), weights) for k, v in raw.items()}
    with (D / "results.csv").open() as f:
        rows = {(r["condition"], r["metric"]): r for r in csv.DictReader(f)
                if r["model"] == m and r["corpus"] == "FSD" and r["timing"] == "seq"}
    for arm, entry in out.items():
        for key, ref in (("S", "S"), ("original", "match")):
            score = entry[key]
            known = rows[arm, ref]
            check = [float(known[k]) for k in ("estimate", "source_low", "source_high", "crossed_low", "crossed_high")]
            np.testing.assert_allclose([score["mean"], *score["source"], *score["crossed"]], check, atol=1.e-6, rtol=0)
    return out


def trials(x):
    # For each stem, hold the other slot fixed. The positive member always comes first.
    assert x.shape[2:] == (4, 4, 2, 2)
    hits, order = [], []
    for j in W:
        pos = np.flatnonzero(BITS[:, j])
        neg = pos ^ (2 if j < 2 else 1)
        assert len(pos) == 2 and not BITS[neg, j].any()
        first, second = x[:, :, pos, j], x[:, :, neg, j]
        hits.append(pred(first) & ~pred(second))
        diff = first.astype(float) - second
        margin = (diff[..., 0] - diff[..., 1]) * [1, -1]
        order.append((margin > 0) + .5 * (margin == 0))
    return np.stack(hits, axis=2), np.stack(order, axis=2)


def transfer(m, weights):
    data, _, _ = load_trial(m, "transfer")
    reference = read(HERE / "transfer.json")["models"][m]["estimates"]
    wide, wrank = trials(data["fixed"])   # load_trial calls the candidate of each study 'fixed'
    fixed, frank = trials(data["frame"])
    values, _ = trials(data["values"])
    diff = wide.astype(float) - fixed
    result = estimate(diff, weights)
    np.testing.assert_allclose([result["mean"], *result["crossed"]], reference["crossed"]["vs_frame"])
    parents = read(HERE / "evidence/transfer/parents.json")["groups"]
    names = np.asarray([[v["target"] for v in row] for row in parents])
    assert names.shape == (len(wide), 4) and len(np.unique(names)) == 31
    drop = {name: float(diff[~(names == name).any(1)].mean() * 100) for name in np.unique(names)}
    return dict(standard=result,
                both_orders=estimate(wide.all(-1).astype(float) - fixed.all(-1), weights),
                ranking=estimate(wrank-frank, weights), omit_name=drop,
                wide_vs_values=dict(gained=int((wide & ~values).sum()), lost=int((~wide & values).sum()),
                                    total=wide.size, changed=int((pred(data["fixed"]) != pred(data["values"])).sum()),
                                    decisions=pred(data["fixed"]).size))


def run():
    first, held = draws(64, True), draws(80, False)
    out = {}
    for m in MODELS:
        a, b = first_questions(m, first), transfer(m, held)
        out[m] = dict(first=a, transfer=b)
        print(m, "Oppose", a["oppose"]["agreement"], "both orders", b["both_orders"], flush=True)
    return dict(models=out, post_hoc=True, resamples=B, first=[SOURCE, RUN], transfer=[GROUP_SEED, FIT_SEED])


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    value = run()
    if args.out:
        args.out.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    else:
        assert value == read(HERE / "prediction_check.json")
        print("Verified the post hoc first-prediction and transfer checks")
