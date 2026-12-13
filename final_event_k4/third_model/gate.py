"""Recompute the eligibility decision from archived next-token logits."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("final_event_k4/third_model")


def gate_statistics(folder=OUT, pairs_path=None):
    pairs = json.loads((pairs_path or folder / "pairs.json").read_text())
    d = pd.read_csv(folder / "dev_scores.csv")
    keys = ["group", "pair", "path", "mode", "gold"]
    expected = {
        (r["group"], i, p, m, j)
        for i, r in enumerate(pairs)
        if r["task"] == "event"
        for j, p in enumerate(r["clips"])
        for m in ("full", "text")
    }
    assert (
        len(d) == len(expected) == 512
        and set(d[keys].itertuples(index=False, name=None)) == expected
    )
    assert np.isfinite(d[["A", "B"]]).all().all()
    d["correct"] = (d.B > d.A) == d.gold
    paired = (
        d.groupby(["group", "mode", "pair"])
        .correct.all()
        .groupby(["group", "mode"])
        .mean()
    )
    single = d.groupby(["group", "mode"]).correct.mean()
    result = {
        "groups": 32,
        "pairs": 128,
        "waveforms": 128,
        "protocol_sha256": hashlib.sha256(
            (folder / "protocol.txt").read_bytes()
        ).hexdigest(),
        "development_logits_sha256": hashlib.sha256(
            (folder / "dev_scores.csv").read_bytes()
        ).hexdigest(),
        "bootstrap_seed": 20261208,
        "bootstrap_draws": 10000,
        "ties": d.assign(tie=d.A == d.B)
        .groupby("mode")
        .tie.sum()
        .astype(int)
        .to_dict(),
    }
    indices = np.random.default_rng(20261208).integers(0, 32, (10000, 32))
    for k, series in (("paired", paired), ("single", single)):
        v = series.unstack()
        assert len(v) == 32
        diff = (v.full - v.text).to_numpy()
        lo, hi = np.quantile(diff[indices].mean(1), [0.025, 0.975])
        result[k] = dict(
            full=v.full.mean(), text=v.text.mean(), gain=diff.mean(), low=lo, high=hi
        )
    result["pass"] = bool(
        result["paired"]["gain"] >= 0.15
        and min(result[k]["low"] for k in ("paired", "single")) > 0
    )
    (folder / "dev_result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    print(gate_statistics())
