"""Audit the common follow-up trials and compute fixed-seed source-group intervals."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("final_event_k4")
THIRD = ROOT / "third_model"
OUT = THIRD / "readout"
Q = ROOT / "query_transfer"
sys.path.insert(0, str(Q.resolve()))
from analyze_external import SEEDS, estimate, single

KEY = ["seed", "domain", "group", "clip", "target", "truth", "writer_truth", "fold"]
METHODS = ["native", "ridge", "pool", "midpoint"]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def trials(seed):
    dest = OUT / str(seed)
    audit = json.loads((dest / "audit.json").read_text())
    assert audit["seed"] == seed and audit["verified_test_tensors"] == 1376
    for col, p in [
        ("predictions_sha256", dest / "predictions.csv"),
        ("decoder_sha256", dest / "decoder.npz"),
        ("writer_sha256", THIRD / str(seed) / "question.pt"),
        ("raw_native_sha256", THIRD / str(seed) / "writer.csv"),
        ("protocol_sha256", OUT / "protocol.txt"),
    ]:
        assert audit[col] == digest(p)
    md = pd.read_csv(dest / "predictions.csv")
    native = pd.read_csv(THIRD / str(seed) / "writer.csv")
    native = native[native["mode"] == "redirect"].rename(
        columns={
            "dataset": "domain",
            "path": "clip",
            "category": "target_name",
            "other_truth": "writer_truth",
        }
    )
    nk = [
        "domain",
        "group",
        "clip",
        "target_name",
        "truth",
        "writer_truth",
        "writer",
        "latent_hash",
    ]
    assert (
        native.groupby(nk).layout.agg(list).apply(lambda v: sorted(v) == [0, 1]).all()
    )
    audited = (
        native.groupby(nk)
        .pred_yes.mean()
        .rename("archived")
        .reset_index()
        .rename(columns={"target_name": "target"})
    )
    j = md.merge(audited, how="left", validate="one_to_one")
    assert md.seed.eq(seed).all() and j.archived.eq(j.native_yes_fraction).all()

    qwen = pd.read_csv(Q / "single_clip" / str(seed) / "single_predictions.csv").assign(
        fold=0
    )
    parts = [qwen]
    for file, domains in [
        ("urban", [(0, "Urban0"), (6, "Urban6")]),
        ("replication", [(0, "DogEngine")]),
    ]:
        raw = pd.read_csv(Q / file / f"scores-{seed}.csv")
        for db, dom in domains:
            a = raw[
                (raw.arm == "targeted")
                & (raw["mode"] == "redirect")
                & (raw.db == db)
                & raw.ridge.notna()
            ].copy()
            a = (
                a.rename(
                    columns={
                        "path": "clip",
                        "category": "name",
                        "other": "writer_truth",
                    }
                )
                .drop(columns="target")
                .rename(columns={"name": "target"})
            )
            a["domain"] = dom
            g = a.groupby(KEY)
            assert g.size().eq(2).all() and g.layout.nunique().eq(2).all()
            assert g[["ridge", "pool", "midpoint"]].nunique().eq(1).all().all()
            parts.append(
                g.agg(
                    ridge=("ridge", "first"),
                    pool=("pool", "first"),
                    midpoint=("midpoint", "first"),
                    native_yes_fraction=("yes", "mean"),
                ).reset_index()
            )
    qw = pd.concat(parts, ignore_index=True)
    x = md.merge(qw, on=KEY, how="outer", indicator=True, validate="one_to_one")
    assert (x["_merge"] == "both").all() and len(md) == len(qw) == audit[
        "eligible_trials"
    ]

    train = json.loads((ROOT / "clips.json").read_text())["train"]
    labels = sorted({q["stem"] for c in train for q in c["questions"]})
    with (
        np.load(dest / "decoder.npz", allow_pickle=False) as b,
        np.load(
            Q / "single_clip" / str(seed) / "decoder.npz", allow_pickle=False
        ) as old,
    ):
        assert labels == b["labels"].tolist() == old["labels"].tolist()
        assert str(b["checkpoint"]) == audit["writer_sha256"] and int(b["seed"]) == seed
    return md, qw


def main():
    source = json.loads((Q / "manifest.json").read_text())
    urban = json.loads((Q / "urban/manifest.json").read_text())
    for db in (0, 6):
        source[f"Urban{db}"] = [c for c in urban if c["db"] == db]
    source["DogEngine"] = json.loads((Q / "replication/manifest.json").read_text())
    train = json.loads((ROOT / "clips.json").read_text())["train"]
    labels = {q["stem"] for c in train for q in c["questions"]}
    pairs = [trials(seed) for seed in SEEDS]
    models = {
        "MiDashengLM": pd.concat([p[0] for p in pairs]),
        "Qwen2-Audio": pd.concat([p[1] for p in pairs]),
    }
    output, flat = {}, []
    for dom, clips in source.items():
        expected = {
            (
                c["group"],
                c["path"],
                c["names"][t],
                c["bits"][t],
                c["bits"][1 - t],
                c.get("fold", 0),
            )
            for c in clips
            for t in range(2)
            if c["stems"][t] in labels
        }
        block = {
            "candidate_questions": 2 * len(clips),
            "eligible_questions": len(expected),
        }
        correct = {}
        strata = dom in ("Urban0", "Urban6", "DogEngine")
        for name, df in models.items():
            a = df[df.domain == dom].copy()
            keys = [k for k in KEY if k not in ("domain", "seed")]
            for s, frame in a.groupby("seed"):
                assert set(
                    frame[keys].itertuples(index=False, name=None)
                ) == expected and len(frame) == len(expected)
            assert a.groupby(keys).pool.nunique().eq(1).all()
            block[name] = single(a, strata)
            correct[name] = a.set_index(KEY)[METHODS].sort_index()
            for s, values in block[name]["by_seed"].items():
                flat.append(
                    dict(
                        domain=dom, model=name, seed=s, eligible=len(expected), **values
                    )
                )
            flat.append(
                dict(
                    domain=dom,
                    model=name,
                    seed="mean",
                    eligible=len(expected),
                    **{k: block[name]["estimates"][k][0] for k in (*METHODS, "prior")},
                )
            )
        diff = (correct["MiDashengLM"] - correct["Qwen2-Audio"]).reset_index()
        diff["ridge_gain_over_native"] = diff.ridge - diff.native
        block["MiDashengLM_minus_Qwen"] = {
            k: estimate(diff, k, strata) for k in (*METHODS, "ridge_gain_over_native")
        }
        output[dom] = block
    (OUT / "summary.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )
    pd.DataFrame(flat).to_csv(OUT / "comparison.csv", index=False)
    print(
        "Verified native memory hashes and predictions, bank provenance, eligible labels and identical trial keys."
    )
    for k, v in output.items():
        print(
            k,
            v["eligible_questions"],
            [
                [
                    round(100 * v[m]["estimates"][x][0], 1)
                    for x in ("native", "ridge", "pool")
                ]
                for m in models
            ],
        )


if __name__ == "__main__":
    main()
