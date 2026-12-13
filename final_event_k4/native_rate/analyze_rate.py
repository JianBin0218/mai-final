"""Check storage geometry and estimate the prespecified paired source effects."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from rate_codec import length

BASE = Path("final_event_k4")
OUT = BASE / "native_rate"
STORE = BASE / "split_store"
sys.path.insert(0, str((BASE / "confirm").resolve()))
from stats import ci, digest


def audit(name, cohort):
    folder = OUT / cohort / name
    root = BASE / ("read_length" if cohort == "held" else "confirm")
    cases = json.loads((root / "manifest.json").read_text())["test"]
    write = json.loads((folder / "write.json").read_text())
    assert write == dict(
        axis=digest(BASE / "decision_axis" / name / "17/axis.pt"),
        basis=digest(STORE / name / "basis.pt"),
        protocol=digest(OUT / "protocol.txt"),
        manifest=digest(root / "manifest.json"),
        fixed=digest(folder / "fixed.pt"),
        native=digest(folder / "native.pt"),
    )
    read = json.loads((folder / "read.json").read_text())
    assert read["write"] == digest(folder / "write.json") and read["scores"] == digest(
        folder / "scores.csv"
    )
    raw = pd.read_csv(folder / "scores.csv", dtype={"id": str})
    arms = ("fixed", "native", "stretch", "down")
    expected = {
        (c["id"], c["group"], c["old"], c["new"], a, o)
        for c in cases
        for a in arms
        for o in (0, 1)
    }
    assert (
        len(raw) == len(expected)
        and set(
            raw[["id", "group", "old", "new", "arm", "layout"]].itertuples(
                index=False, name=None
            )
        )
        == expected
    )
    assert raw.ms.gt(0).all() and np.isfinite(raw[["ms", "A", "B"]]).all().all()
    width, rank = torch.load(STORE / name / "basis.pt", weights_only=True)[
        "basis"
    ].shape
    archives = [
        torch.load(folder / (k + ".pt"), weights_only=True) for k in ("fixed", "native")
    ]
    assert all(set(z) == {c["id"] for c in cases} for z in archives)
    first = raw[raw.layout == 0].set_index(["id", "arm"])
    for cid, f in archives[0].items():
        z = archives[1][cid]
        n = length(z)
        assert n == length(f) and f[0, 0] == z[0, 0]
        for arm in arms:
            is_fixed = arm in ("fixed", "stretch")
            rec = f if is_fixed else z
            count = 64 if is_fixed else n
            r = min(rank, (4 * width - 3) // count)
            row = first.loc[(cid, arm)]
            assert (
                int(row["rank"]) == r
                and row.archive_frames == count
                and row.source_frames == n
            )
            assert row.positions == (n if arm in ("stretch", "native") else 64)
            assert (
                rec.shape == (4, width)
                and rec.dtype == torch.bfloat16
                and torch.isfinite(rec).all()
            )
            assert not rec.flatten()[1 + r * count : -2].count_nonzero()
    scores = pd.read_csv(root / name / "17.csv", dtype={"id": str})
    full = scores[(scores.arm == "full") & (scores.question == "followup")]
    parts = [raw, full]
    if cohort == "held":
        lengths = full[full.layout == 0].set_index("id").read_length
        assert (
            first.xs("native", level="arm")
            .source_frames.sort_index()
            .equals(lengths.sort_index())
        )
    else:
        ref = pd.read_csv(STORE / "broad" / name / "17/reads.csv", dtype={"id": str})
        ref = (
            ref[(ref.arm == "packed") & (ref.question == "followup")]
            .set_index(["id", "layout"])
            .sort_index()
        )
        fixed = raw[raw.arm == "fixed"].set_index(["id", "layout"]).sort_index()
        assert np.array_equal(ref[["A", "B"]], fixed[["A", "B"]])
        old = torch.load(STORE / "broad" / name / "17/records.pt", weights_only=True)
        assert all(
            torch.equal(f.flatten()[:-2], old[cid].flatten()[:-2])
            for cid, f in archives[0].items()
        )
        opus = pd.read_csv(
            BASE / "wave_cache" / "broad" / name / "scores.csv", dtype={"id": str}
        )
        parts.append(opus[opus.arm == "opus"])
    rows = pd.concat(parts, ignore_index=True)
    rows["correct"] = ((rows.B > rows.A) == rows.layout.astype(bool)) == rows.new
    rows["both_correct"] = rows.groupby(
        ["arm", "group", "old", "layout"]
    ).correct.transform("all")
    frames = {
        a: d.groupby("group")[["correct", "both_correct"]].mean()
        for a, d in rows.groupby("arm")
    }
    for k in ("fixed", "stretch", "down", "full", "opus"):
        if k in frames:
            frames["native_minus_" + k] = frames["native"] - frames[k]
    est = {a: ci(v) for a, v in frames.items()}
    perf = (
        raw[raw.layout == 0]
        .groupby("arm")[["source_frames", "archive_frames", "positions", "rank", "ms"]]
        .median()
    )
    return dict(
        estimates=est,
        median=perf.to_dict(orient="index"),
        improves=bool(
            est["native"]["correct"][1] > 0.5 + 1e-12
            and est["native_minus_fixed"]["correct"][1] > 1e-12
        ),
        beyond_stretch=bool(est["native_minus_stretch"]["correct"][1] > 1e-12),
    )


if __name__ == "__main__":
    result = {
        k: {m: audit(m, k) for m in ("qwen", "dasheng")} for k in ("held", "broad")
    }
    (OUT / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
