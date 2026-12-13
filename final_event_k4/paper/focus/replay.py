"""Independently reproduce the linked estimates from the included CSVs using NumPy only."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = [17, 23, 41]
MODELS = ["qwen", "dasheng"]
DOMAINS = ["ESC", "DESED"]


def rows(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def measurements(r):
    native, edit, sham = [
        np.array([int(r[arm + "_0"]), int(r[arm + "_1"])])
        for arm in ("original", "transplant", "sham")
    ]
    old, new = int(r["old"]), int(r["new"])
    base = float(r["ridge"])
    slope = float(r["weight_dot_axis"])
    changed = base + float(r["shift"]) * slope
    center = base - float(r["coordinate"]) * slope
    check([changed, center], [float(r["transplanted"]), float(r["centered"])])
    flip = (base > 0) != (changed > 0)
    v = dict(
        native_flip=(native != edit).mean(), sham_flip=(native != sham).mean(),
        ridge_flip=float(flip), native_acc=(native == new).mean(),
        native_after=(edit == new).mean(), ridge_acc=float((base > 0) == new),
        centered_acc=float((center > 0) == new), transplanted_acc=float((changed > 0) == new),
        pooled_acc=float((float(r["pooled"]) > 0) == new),
        native_toward=(edit != old).mean() - (native != old).mean(),
        native_toward_over_sham=(edit != old).mean() - (sham != old).mean(),
        ridge_toward=int((changed > 0) != old) - int((base > 0) != old),
    )
    for metric, arm in (("native_tie", "original"), ("patch_tie", "transplant")):
        v[metric] = sum(int(r[f"tie_{arm}_{i}"]) for i in range(2)) / 2
    v["flip_gap"] = v["native_flip"] - v["ridge_flip"]
    v["native_flip_over_sham"] = v["native_flip"] - v["sham_flip"]
    v["ridge_edit_cost"] = v["ridge_acc"] - v["transplanted_acc"]
    v["ridge_center_cost"] = v["ridge_acc"] - v["centered_acc"]
    v["ridge_vs_pool"] = v["ridge_acc"] - v["pooled_acc"]
    v["ridge_vs_native"] = v["ridge_acc"] - v["native_acc"]
    v["centered_vs_chance"] = v["centered_acc"] - .5
    return v


def replay(block, ref, seed_refs, counts):
    # A donor must be present, use the same two questions and preserve the second label.
    lookup = {(r["seed"], r["path"], r["writer"]): r for r in block}
    assert len(lookup) == len(block) == 3 * ref["states_per_seed"]
    assert len({r["target"] for r in block}) == ref["classes"]
    assert len({r["path"] for r in block}) == ref["clips"]
    pairs = defaultdict(list)
    groups = defaultdict(list)
    for i, r in enumerate(block):
        other = lookup[r["seed"], r["donor"], r["writer"]]
        for k in ("group", "writer_stem", "target_stem", "new"):
            assert other[k] == r[k]
        assert other["old"] != r["old"] and other["donor"] == r["path"]
        assert r["original_sha256"] != r["edited_sha256"]
        assert abs(float(r["coordinate"]) + float(r["shift"]) - float(other["coordinate"])) < 2e-4
        groups[int(r["group"])].append(i)
        pairs[r["group"], r["writer"], r["seed"], r["old"]].append(i)
    assert len(groups) == ref["groups"]
    metrics = sorted(ref["estimates"])
    values = np.array([[m[k] for k in metrics] for m in map(measurements, block)])
    col = {k: values[:, i] for i, k in enumerate(metrics)}
    check([2 * col["native_flip"].sum(), col["ridge_flip"].sum(), 2 * len(block), len(block)],
          [counts[k] for k in ("native_flips", "ridge_flips", "native_total", "ridge_total")])
    for ps in pairs.values():
        assert len(ps) == 2 and {block[i]["new"] for i in ps} == {"0", "1"}
    check(np.mean([col["centered_acc"][p].prod() for p in pairs.values()]), counts["paired"]["centered"])
    for seed in SEEDS:
        ix = [i for i, r in enumerate(block) if int(r["seed"]) == seed]
        assert len(ix) == int(seed_refs[seed]["n"]) == ref["states_per_seed"]
        check(values[ix].mean(axis=0), [float(seed_refs[seed][k]) for k in metrics])

    # One draw is a vector of source-quartet multiplicities, shared across all endpoints.
    idx = [groups[k] for k in sorted(groups)]
    n = len(idx)
    sizes = np.array([len(ix) for ix in idx])
    sums = np.vstack([values[ix].sum(axis=0) for ix in idx])
    draws = np.random.default_rng(20261212).multinomial(n, [1/n]*n, 10000)
    boot = (draws @ sums) / (draws @ sizes[:, None])
    actual = np.vstack([values.mean(axis=0), np.percentile(boot, [2.5, 97.5], axis=0)]).T
    check(actual, [ref["estimates"][k] for k in metrics])
    gap, low, high = actual[metrics.index("flip_gap")] * 100
    print(f'{block[0]["domain"]:6} {block[0]["model"]:8} {len(block):4} states, '
          f'{col["native_flip"].mean():.1%} vs {col["ridge_flip"].mean():.1%} flips, '
          f'gap {gap:.1f} [{low:.1f}, {high:.1f}] pp, centered {col["centered_acc"].mean():.1%}')


def main():
    if not __debug__:
        raise RuntimeError("Checks require Python assertions enabled")
    doc = json.loads((HERE / "linked.json").read_text())
    counts = json.loads((HERE / "evidence.json").read_text())["counts"]
    for name, digest in doc["tables"].items():
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, name
    data, seeds = rows("linked.csv"), rows("seeds.csv")
    assert len(data) == 1848 and len(seeds) == 12
    for domain in DOMAINS:
        for model in MODELS:
            key = f"{domain}/{model}"
            selected = [r for r in data if (r["domain"], r["model"]) == (domain, model)]
            refs = {int(r["seed"]): r for r in seeds if (r["domain"], r["model"]) == (domain, model)}
            replay(selected, doc["results"][key], refs, counts[key])
    print("Verified linked donors, analytic edits, paired counts, all seed estimates and 95% intervals.")


if __name__ == "__main__":
    main()
