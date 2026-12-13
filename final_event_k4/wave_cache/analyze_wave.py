"""Audit byte budgets and predictions and calculate quartet-paired contrasts."""

import hashlib
import io
import json

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from prepare_codec import OUT, STORE, cohort, digest, validate_blob, decoded_reference
from stats import ci


def main():
    report = {}
    decoded = []
    for group in ("fresh", "broad"):
        split, root = cohort(group)
        report[group] = {}
        for name in ("qwen", "dasheng"):
            folder = OUT / group / name
            streams = json.loads((folder / "streams.json").read_text())
            aud = json.loads((folder / "audit.json").read_text())
            assert aud["scores"] == digest(folder / "scores.csv") and aud[
                "protocol"
            ] == streams["protocol"] == digest(OUT / "protocol.txt")
            assert aud["streams"] == digest(folder / "streams.json") and aud[
                "basis"
            ] == digest(STORE / name / "basis.pt")
            assert streams["source"] == digest(root / name / "17/records.pt")
            records = torch.load(root / name / "17/records.pt", weights_only=True)
            meta = {r["id"]: r for r in streams["items"]}
            raw = pd.read_csv(folder / "scores.csv", dtype={"id": str})
            expected = {
                (c["id"], c["group"], c["old"], c["new"], a, o)
                for c in split["test"]
                for a in ("packed", "opus", "resident")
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
            assert np.isfinite(raw[["A", "B", "ms"]]).all().all() and raw.ms.gt(0).all()
            vals = raw.set_index(["arm", "id", "layout"]).sort_index()
            assert vals.loc["opus", ["A", "B"]].equals(vals.loc["resident", ["A", "B"]])
            ref = pd.read_csv(root / name / "17/reads.csv", dtype={"id": str})
            ref = (
                ref[(ref.arm == "packed") & (ref.question == "followup")]
                .set_index(["id", "layout"])
                .sort_index()
            )
            assert np.array_equal(ref[["A", "B"]], vals.loc["packed", ["A", "B"]])
            pcm = decoded_reference(group, name)
            for c in split["test"]:
                cid = c["id"]
                arch = records[cid]
                m = meta[cid]
                p = folder / (cid + ".opusbin")
                assert p.stat().st_size == m["bytes"] <= m["budget"] == arch.numel() * 2
                blob = p.read_bytes()
                validate_blob(
                    blob, m, arch.flatten()[:1].view(torch.uint8).numpy().tobytes(), pcm
                )
                y, sr = sf.read(io.BytesIO(blob[2:]), dtype="float32")
                assert (
                    y.ndim == 1
                    and np.isfinite(y).all()
                    and abs(len(y) / sr - m["samples"] / 16000) <= 1 / 8000
                )
                decoded.append(
                    dict(
                        cohort=group,
                        model=name,
                        id=cid,
                        rate=sr,
                        samples=len(y),
                        sha256=hashlib.sha256(y.tobytes()).hexdigest(),
                    )
                )
            full = pd.read_csv(root / name / "17/baselines.csv", dtype={"id": str})
            full = full[(full.arm == "full") & (full.question == "followup")]
            rows = pd.concat([raw, full], ignore_index=True)
            rows["correct"] = (
                (rows.B > rows.A) == rows.layout.astype(bool)
            ) == rows.new
            rows["both_correct"] = rows.groupby(
                ["arm", "group", "old", "layout"]
            ).correct.transform("all")
            frames = {
                a: r.groupby("group")[["correct", "both_correct"]].mean()
                for a, r in rows.groupby("arm")
            }
            for base in ("packed", "full"):
                frames["opus_minus_" + base] = frames["opus"] - frames[base]
            metrics = {a: ci(frame) for a, frame in frames.items()}
            first = raw[raw.layout == 0]
            perf = (
                first.groupby("arm")[["ms", "positions", "bytes"]]
                .median()
                .to_dict(orient="index")
            )
            report[group][name] = dict(
                estimates=metrics, median=perf, device=aud["device"]
            )
    (OUT / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    pd.DataFrame(decoded).to_csv(OUT / "decoded_sha256.csv", index=False)


if __name__ == "__main__":
    main()
