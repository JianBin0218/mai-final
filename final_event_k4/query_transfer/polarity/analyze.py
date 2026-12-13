"""Pair logically complementary prompts on the same clip, layout and writer memory."""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze_external import estimate, ROOT, SEEDS


def main():
    raw = pd.concat([pd.read_csv(ROOT / "polarity" / f"scores-{s}.csv") for s in SEEDS])
    assert np.isfinite(raw[["A", "B"]]).all().all()
    assert raw.yes.eq((raw.B > raw.A) == raw.layout.astype(bool)).all()
    inputs = json.loads((ROOT / "manifest.json").read_text())
    inputs["Urban"] = [
        c
        for c in json.loads((ROOT / "urban" / "manifest.json").read_text())
        if c["db"] == 0
    ]
    result = {}
    for domain, rows in raw.groupby("domain"):
        expected = {
            (c["path"], t, c["names"][t], c["bits"][t], c["group"], o)
            for c in inputs[domain]
            for t in (0, 1)
            for o in (0, 1)
        }
        key = ["path", "target", "event", "presence", "group", "layout"]
        actual = rows.pivot(
            index=["seed", "arm"] + key, columns="word", values="yes"
        ).reset_index()
        assert actual.notna().all().all()
        for (s, arm), d in actual.groupby(["seed", "arm"]):
            assert set(d[key].itertuples(index=False, name=None)) == expected
        assert set(zip(actual.seed, actual.arm)) == {
            (s, arm) for s in SEEDS for arm in ("question", "audio_only")
        } | {(17, "full"), (17, "text")}
        actual["fold"] = actual.group // 4 + 1
        stratify = domain == "Urban"
        actual["flip"] = (actual.present != actual.absent).astype(float)
        actual["positive_correct"] = (actual.present == actual.presence).astype(float)
        actual["negative_correct"] = (actual.absent != actual.presence).astype(float)
        actual["both"] = actual.positive_correct * actual.negative_correct
        metrics = ["flip", "positive_correct", "negative_correct", "both"]
        summary = {
            arm: {m: estimate(d, m, stratify) for m in metrics}
            for arm, d in actual.groupby("arm")
        }
        full = actual[actual.arm == "full"][key + metrics]
        cmp = actual[actual.arm == "question"].merge(
            full, on=key, suffixes=("", "_full"), validate="many_to_one"
        )
        for m in metrics:
            cmp[m] -= cmp[m + "_full"]
        summary["question_minus_full"] = {
            m: estimate(cmp, m, stratify) for m in metrics
        }
        summary["per_seed"] = (
            actual.groupby(["seed", "arm"])[metrics]
            .mean()
            .reset_index()
            .to_dict("records")
        )
        result[domain] = summary
    (ROOT / "polarity" / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
