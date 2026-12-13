"""Audit archives, reconstructed reads and paired outcomes."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

BASE = Path("final_event_k4")
STUDY = BASE / "split_store"
COHORT = os.environ.get("EVENT_STORE_COHORT", "fresh")
if COHORT not in ("fresh", "broad"):
    raise ValueError(COHORT)
OUT = STUDY if COHORT == "fresh" else STUDY / "broad"
MANIFEST = (STUDY if COHORT == "fresh" else BASE / "confirm") / "manifest.json"
sys.path.insert(0, str((BASE / "confirm").resolve()))
from stats import SEEDS, audit, ci, digest, gate, units


def clips(split):
    return json.loads(MANIFEST.read_text())[split]


def gate_decision(name):
    return gate(OUT / name, clips("dev"))


def verify_write(name, seed):
    folder, dest = OUT / name, OUT / name / str(seed)
    ckpt = (
        BASE / "third_model" / str(seed)
        if name == "dasheng"
        else (BASE if seed == 17 else BASE / f"seed-{seed}")
    )
    meta = json.loads((dest / "write.json").read_text())
    assert meta == dict(
        seed=seed,
        source=digest(ckpt / "question.pt"),
        axis=digest(BASE / "decision_axis" / name / str(seed) / "axis.pt"),
        basis=digest(STUDY / name / "basis.pt"),
        manifest=digest(MANIFEST),
        protocol=digest(OUT / "protocol.txt"),
        records=digest(dest / "records.pt"),
        baselines=digest(dest / "baselines.csv"),
        cached_full=digest(folder / "cached_full.pt"),
    )


def tensor_hash(x):
    import hashlib

    return hashlib.sha256(
        x.contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def checked_frames(name, seed, items):
    verify_write(name, seed)
    folder, dest = OUT / name, OUT / name / str(seed)
    assert json.loads((dest / "read.json").read_text()) == dict(
        scores=digest(dest / "reads.csv"), write=digest(dest / "write.json")
    )
    base = pd.read_csv(dest / "baselines.csv", dtype={"id": str})
    reads = pd.read_csv(dest / "reads.csv", dtype={"id": str})
    audit(
        base,
        items,
        ["writer"] + (["full", "pool4", "means64"] if seed == 17 else []),
        seed,
    )
    audit(reads, items, ["packed", "cached_full", "swap", "acoustic"], seed)
    records = torch.load(dest / "records.pt", weights_only=True)
    cached = torch.load(folder / "cached_full.pt", weights_only=True)
    params = torch.load(STUDY / name / "basis.pt", weights_only=True)
    d, r = params["basis"].shape
    assert r == (4 * d - 1) // 64 and params["center"].shape == (d,)
    assert set(records) == set(cached) == {c["id"] for c in items}
    donor = {(c["group"], c["old"], c["new"]): c["id"] for c in items}
    indexed = reads.set_index(["id", "arm", "question", "layout"])
    full = pd.read_csv(folder / "17/baselines.csv", dtype={"id": str})
    scores = full[(full.arm == "full") & (full.question == "matched")].set_index(
        ["id", "layout"]
    )
    for c in items:
        i = c["id"]
        other = donor[c["group"], c["old"], 1 - c["new"]]
        z = records[i]
        assert (
            z.dtype == torch.bfloat16 and z.shape == (4, d) and torch.isfinite(z).all()
        )
        assert not z.flatten()[1 + 64 * r :].count_nonzero()
        assert torch.equal(z.flatten()[1:], cached[i].flatten()[1:])
        m0, m1 = (scores.loc[(i, o)] for o in (0, 1))
        margin = (m0.A - m0.B + m1.B - m1.A) / 2
        assert float(cached[i][0, 0]) == float(
            torch.tensor(margin, dtype=torch.bfloat16)
        )
        swap = records[other].clone()
        swap[0, 0] = z[0, 0]
        for arm, rec in [
            ("packed", z),
            ("swap", swap),
            ("cached_full", cached[i]),
            ("acoustic", z),
        ]:
            assert indexed.loc[(i, arm, "matched", 0), "hash"] == tensor_hash(rec)
            for o in (0, 1):
                a = indexed.loc[(i, arm, "followup", o)]
                b = indexed.loc[
                    (other if arm == "swap" else i, "packed", "followup", o)
                ]
                assert a.A == b.A and a.B == b.B
                if arm != "acoustic":
                    orig = indexed.loc[(i, arm, "matched", o)]
                    assert ((orig.B > orig.A) == bool(o)) == bool(rec[0, 0] > 0)
    return pd.concat([base, reads])


def main():
    result, flat, stems = {}, [], []
    items = clips("test")
    for name in ("qwen", "dasheng"):
        g = gate_decision(name)
        assert g == json.loads((OUT / name / "gate.json").read_text())
        result[name] = {"gate": g}
        if not g["passed"]:
            continue
        data = pd.concat([checked_frames(name, s, items) for s in SEEDS])
        frames = {a: units(v) for a, v in data.groupby("arm")}
        means = {a: v.groupby("group").mean() for a, v in frames.items()}
        for a, b in [
            ("packed", "writer"),
            ("packed", "swap"),
            ("packed", "cached_full"),
            ("packed", "acoustic"),
            ("acoustic", "pool4"),
            ("acoustic", "means64"),
            ("cached_full", "writer"),
        ]:
            means[f"{a}_minus_{b}"] = means[a] - means[b]
        estimates = {k: ci(v) for k, v in means.items()}
        targets = pd.Series({c["group"]: c["tlabel"] for c in items}, name="event")
        for arm, frame in means.items():
            by_group = frame[["correct_followup", "correct_matched"]].join(
                targets.rename_axis("group")
            )
            assert by_group.event.notna().all()
            by_stem = by_group.groupby("event")
            for event, row in by_stem.mean().iterrows():
                stems.append(
                    dict(
                        model=name,
                        arm=arm,
                        event=event,
                        quartets=int(by_stem.size()[event]),
                        **row,
                    )
                )
            estimates[arm]["equal_stem_followup_mean"] = float(
                by_stem.correct_followup.mean().mean()
            )
        width, rank = torch.load(STUDY / name / "basis.pt", weights_only=True)[
            "basis"
        ].shape
        delta = estimates["packed_minus_writer"]
        useful = (
            delta["correct_followup"][1] > 1e-12
            and delta["correct_matched"][1] > -0.05 + 1e-12
            and estimates["packed"]["correct_followup"][1] > 0.5 + 1e-12
        )
        result[name].update(
            estimates=estimates,
            practical=bool(useful),
            payload_control=bool(
                estimates["packed_minus_swap"]["correct_followup"][1] > 1e-12
            ),
            code_bytes=4 * width * 2,
            shared_basis_bytes=(width * rank + width) * 4,
            rank=rank,
            width=width,
        )
        for a, f in frames.items():
            for seed, v in f.groupby("seed").mean().iterrows():
                flat.append(dict(model=name, arm=a, seed=seed, **v))
    (OUT / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    if flat:
        pd.DataFrame(flat).to_csv(OUT / "by_seed.csv", index=False)
        pd.DataFrame(stems).to_csv(OUT / "by_event.csv", index=False)


if __name__ == "__main__":
    main()
