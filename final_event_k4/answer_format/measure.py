"""Audit unrestricted generations and calculate source-quartet paired contrasts."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from labels import DIRECT, NAMING, mentioned, polarity

BASE = Path("final_event_k4")
OUT = BASE / "answer_format"
sys.path.insert(0, str((BASE / "confirm").resolve()))
from stats import SEEDS, ci, digest


def fingerprints(name, seed):
    ckpt = BASE / "third_model" / str(seed) if name == "dasheng" else (BASE if seed == 17 else BASE / f"seed-{seed}")
    return dict(source=digest(ckpt / "question.pt"), axis=digest(BASE / "decision_axis" / name / str(seed) / "axis.pt"),
                protocol=digest(OUT / "protocol.txt"), labels=digest(OUT / "labels.py"),
                manifest=digest(BASE / "confirm/manifest.json"), seed=seed)


def reference(name, seed, stage):
    root = BASE / "confirm" / name
    p = root / ("gate.csv" if stage == "dev" else "17.csv")
    df = pd.read_csv(p, dtype={"id":str}).drop_duplicates(["id", "arm"])
    ref = {(r.id, r.arm): r.hash for r in df.itertuples() if r.arm in ("full", "pool")}
    if stage == "test":
        path = BASE / "decision_axis" / name / str(seed) / "scores.csv"
        data = pd.read_csv(path)
        rows = data[(data.domain == "FSD50K") & (data.layout == 0) & (data.question == "matched")]
        for r in rows.itertuples():
            ref[Path(r.path).stem, r.arm] = r.hash
    return ref


def read(name, stage, seed, formats):
    known = json.loads((BASE / "confirm/manifest.json").read_text())[stage]
    items = {str(c["id"]): c for c in known}
    inverse = {(c["group"], c["old"], c["new"]): str(c["id"]) for c in known}
    folder = OUT / name
    key = "dev" if stage == "dev" else str(seed)
    path = folder / f"{key}.jsonl"
    meta = json.loads((folder / f"{key}.audit.json").read_text())
    eos = meta["eos"]
    assert meta == dict(**fingerprints(name, seed), eos=eos, scores=digest(path))
    refs = reference(name, seed, stage)
    arms = ["full", "text"] if stage == "dev" else ["original","transplant","sham","donor"] + (["full","pool"] if seed == 17 else [])
    expected = {(c, arm, fmt) for c in items for arm in arms for fmt in formats}
    results = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        fmt, arm, cid = r["fmt"], r["arm"], r["id"]
        expected.remove((cid, arm, fmt))
        c = items[cid]
        assert r["seed"] == seed and r["group"] == c["group"]
        assert r["prompt"] == (NAMING if fmt == "naming" else c["followup"] + DIRECT)
        assert r["hash"] == (None if arm == "text" else refs[cid,arm])
        assert r["donor"] == (None if stage == "dev" else inverse[c["group"],1-c["old"],c["new"]])
        cap = 32 if fmt == "naming" else 8
        ids = r["tokens"]
        assert 0 < len(ids) <= cap and r["ended"] == (ids[-1] in eos)
        assert not set(ids[:-1]).intersection(eos) and (r["ended"] or len(ids) == cap)
        row = dict(seed=seed, group=c["group"], arm=arm, fmt=fmt,
                   length=len(ids)-r["ended"], truncated=not r["ended"])
        if fmt == "naming":
            old = mentioned(r["text"], c["wlabel"])
            target = mentioned(r["text"], c["tlabel"])
            for label, val, truth in (("first",old,c["old"]), ("target",target,c["new"])):
                row.update({label: val == truth, label+"_mention":val,
                            label+"_recall":val if truth else np.nan,
                            label+"_false_positive":val if not truth else np.nan})
            row.update(agreement=old != c["old"], neither=not (old or target))
        else:
            answer = polarity(r["text"])
            row.update(valid=answer is not None, target=answer == c["new"],
                       agreement=0.5 if answer is None else float(answer != c["old"]),
                       old_agreement=0.5 if answer is None else float(answer == c["old"]))
        results.append(row)
    assert not expected
    return pd.DataFrame(results)


def groups(d):
    numeric = d.drop(columns=["arm", "fmt"]).set_index(["seed", "group"]).astype(float)
    return numeric.groupby(level=["seed", "group"]).mean().dropna(axis=1, how="all")


def agreement_interval(frame):
    # Four recordings per group and half-credit for an invalid direct response.
    # Resample integer agreement counts to preserve mathematically zero bounds.
    counts = frame["agreement"] * 8
    assert np.allclose(counts, counts.round())
    totals = counts.round().astype(int).groupby("group").sum().sort_index().to_numpy()
    seeds = frame.index.get_level_values("seed").nunique()
    ix = np.random.default_rng(20261211).integers(len(totals), size=(10000, len(totals)))
    denom = 8 * seeds * len(totals)
    lo, hi = np.quantile(totals[ix].sum(1), [.025, .975])
    return [float(n / denom) for n in (totals.sum(), lo, hi)]


def gate(name):
    df = read(name, "dev", 17, ["direct","naming"])
    report = {}
    for fmt, rows in df.groupby("fmt"):
        full, text = (groups(rows[rows.arm == a]) for a in ("full","text"))
        estimate, delta = ci(full), ci(full - text)
        if fmt == "naming":
            passed = all(estimate[k][0] >= 0.575 and delta[k][1] > 0 for k in ("first","target"))
        else:
            passed = estimate["target"][0] >= .6 and estimate["valid"][0] >= .9 and delta["target"][1] > 0
        report[fmt] = dict(passed=bool(passed), full=estimate, text=ci(text), difference=delta)
    return report


def main():
    result, flat = {}, []
    for name in ("qwen","dasheng"):
        gates = gate(name)
        assert gates == json.loads((OUT / name / "gate.json").read_text())
        result[name] = {"gates":gates, "test":{}}
        formats = [k for k, v in gates.items() if v["passed"]]
        if not formats:
            continue
        data = pd.concat([read(name, "test", seed, formats) for seed in SEEDS])
        for fmt, rows in data.groupby("fmt"):
            arms = {a:groups(f) for a,f in rows.groupby("arm")}
            for base in ("original","sham","donor"):
                arms[f"transplant_minus_{base}"] = arms["transplant"] - arms[base]
            estimates = {k:ci(v) for k,v in arms.items()}
            for arm, frame in arms.items():
                estimates[arm]["agreement"] = agreement_interval(frame)
            passed = all(estimates[f"transplant_minus_{k}"]["agreement"][1] > 0 for k in ("original","sham"))
            result[name]["test"][fmt] = dict(estimates=estimates, meets_endpoint=bool(passed))
            for arm, group in arms.items():
                for seed, v in group.groupby("seed").mean().iterrows():
                    flat.append(dict(model=name, fmt=fmt, seed=seed, arm=arm, **v))
    (OUT / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    if flat:
        pd.DataFrame(flat).to_csv(OUT / "by_seed.csv", index=False)


def verify_cached(name, stage, seed):
    folder = OUT / name
    if stage == "dev":
        result = gate(name)
        p = folder / "gate.json"
        if p.exists():
            assert result == json.loads(p.read_text())
        else:
            p.write_text(json.dumps(result, indent=2) + "\n")
    else:
        result = gate(name)
        assert result == json.loads((folder / "gate.json").read_text())
        read(name, stage, seed, [k for k, v in result.items() if v["passed"]])


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        verify_cached(sys.argv[1], sys.argv[2], int(sys.argv[3]))
