"""Score both read lengths, verifying the quartet labels and swapped-record join."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

PANEL = Path("final_event_k4/model_panel")
OUT = PANEL / "voxtral_store"
MANIFEST = PANEL.parent / "query_transfer/manifest.json"
SEEDS = (17, 23, 41)
JOIN = ["group", "path", "target", "layout", "seed"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(domain, scores, clips, waveform=False):
    conditions = {"native"} if waveform else {4, 64}
    manifest = []
    for c in clips:
        for t, bit in enumerate(c["bits"]):
            manifest.append(
                {
                    "group": c["group"],
                    "path": c["path"],
                    "target": t,
                    "truth": bit,
                    "other": c["bits"][1 - t],
                    "stem": c["stems"][t],
                }
            )
    frame = scores.merge(pd.DataFrame(manifest), on=JOIN[:3], validate="many_to_one")
    assert len(frame) == len(scores) == 32 * 4 * 2 * 2 * 3 * len(conditions)
    key = JOIN + ["positions"]
    assert not frame.duplicated(key).any() and set(frame.seed) == set(SEEDS)
    assert set(frame.layout) == {0, 1} and set(frame.positions) == conditions
    assert np.isfinite(frame[["A", "B", "scalar"]]).all().all()
    assert (
        frame.groupby(["path", "target", "positions", "layout"])[["A", "B"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
    assert frame.groupby(["path", "target", "seed"]).scalar.nunique().eq(1).all()
    frame["acoustic"] = (frame.B > frame.A) == frame.layout.astype(bool)
    donor_keys = [
        "group",
        "target",
        "stem",
        "other",
        "truth",
        "layout",
        "seed",
        "positions",
    ]
    donors = frame[donor_keys + ["acoustic", "path"]].rename(
        columns={"acoustic": "swapped", "path": "donor"}
    )
    donors.truth = 1 - donors.truth
    frame = frame.merge(donors, on=donor_keys, validate="one_to_one")
    assert len(frame) == len(scores) and frame.path.ne(frame.donor).all()
    writer = pd.concat(
        [pd.read_csv(PANEL / "voxtral" / str(s) / "writer.csv") for s in SEEDS]
    )
    full = pd.read_csv(PANEL / "voxtral/17/full.csv")
    for mode, items in [("matched", writer), ("redirect", writer), ("base", full)]:
        join = JOIN if mode != "base" else JOIN[:-1]
        selected = items[(items.dataset == domain) & (items["mode"] == mode)]
        pred = selected[join + ["truth", "other_truth", "pred_yes"]].rename(
            columns={"pred_yes": mode, "other_truth": "other"}
        )
        if mode == "matched":
            semantics = (selected.A - selected.B) * (1 - 2 * selected.layout)
            pred["answer_cache"] = (
                semantics.groupby(
                    [selected[k] for k in join if k != "layout"]
                ).transform("mean")
                > 0
            )
        frame = frame.merge(pred, on=join + ["truth", "other"], validate="many_to_one")
        assert len(frame) == len(scores)
    frame["repeat"] = frame.scalar > 0
    cols = [
        "repeat",
        "acoustic",
        "swapped",
        "matched",
        "redirect",
        "base",
        "answer_cache",
    ]
    correct = frame[cols].eq(frame.truth, axis=0)
    groups = frame[["group", "target", "other", "layout", "seed", "positions"]]
    pairs = correct.groupby([groups[k] for k in groups])
    assert pairs.size().eq(2).all()
    accuracy = pd.concat(
        [groups, correct, pairs.transform("all").add_suffix("_pair")], axis=1
    )
    metrics = cols + [s + "_pair" for s in cols]
    by_seed = accuracy.groupby(["positions", "seed"])[metrics].mean()
    prefix = "opus_" if waveform else ""
    by_seed.to_csv(OUT / (prefix + domain + "_by_seed.csv"))
    by_group = accuracy.groupby(["positions", "group"])[metrics].mean()
    draws = np.random.default_rng(20261209).integers(32, size=(10000, 32))
    result = {}
    for length, group in by_group.groupby(level=0):
        group = group.droplevel(0).copy()
        assert len(group) == 32
        group["followup_gain"] = group.acoustic - group.redirect
        group["matched_gain"] = group["repeat"] - group.matched
        group["payload_gain"] = group.acoustic - group.swapped
        group["scalar_minus_answer_cache"] = group["repeat"] - group.answer_cache
        group["scalar_minus_always_acoustic"] = group["repeat"] - group.acoustic
        group["acoustic_minus_full"] = group.acoustic - group.base
        if not waveform:
            group["minus_four"] = group.acoustic - by_group.loc[4].acoustic
        block = {}
        for col, val in group.items():
            lo, hi = np.quantile(val.to_numpy()[draws].mean(axis=1), [0.025, 0.975])
            block[col] = {"mean": val.mean(), "low": lo, "high": hi}
        block["passed"] = all(
            block[k]["low"] > threshold
            for k, threshold in [
                ("followup_gain", 0),
                ("matched_gain", -0.05),
                ("acoustic", 0.5),
                ("payload_gain", 0),
            ]
        )
        result[str(length)] = block
    return result


def main():
    audit = json.loads((OUT / "read.json").read_text())
    write = json.loads((OUT / "write.json").read_text())
    assert audit["scores"] == sha(OUT / "read.csv") and audit["write"] == sha(
        OUT / "write.json"
    )
    assert write["manifest"] == sha(MANIFEST) and write["protocol"] == sha(
        OUT / "protocol.txt"
    )
    scores = pd.read_csv(OUT / "read.csv")
    assert len(scores) == audit["rows"] and set(scores.domain) == {"ESC", "DESED"}
    manifest = json.loads(MANIFEST.read_text())

    def report(result, file):
        (OUT / file).write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
        for dom, lengths in result.items():
            for length, block in lengths.items():
                print(
                    dom,
                    length,
                    {
                        k: tuple(round(float(100 * v), 1) for v in block[k].values())
                        for k in (
                            "matched",
                            "repeat",
                            "redirect",
                            "acoustic",
                            "base",
                            "matched_gain",
                            "followup_gain",
                            "payload_gain",
                        )
                    },
                    block["passed"],
                )

    report(
        {
            d: summarize(d, scores[scores.domain == d], manifest[d])
            for d in ("ESC", "DESED")
        },
        "summary.json",
    )
    if (OUT / "opus_read.json").exists():
        audit = json.loads((OUT / "opus_read.json").read_text())
        assert audit["scores"] == sha(OUT / "opus_read.csv") and audit["write"] == sha(
            OUT / "opus_write.json"
        )
        streams = json.loads((OUT / "opus_write.json").read_text())
        assert streams["source"] == sha(OUT / "write.json") and streams[
            "protocol"
        ] == sha(OUT / "opus_protocol.txt")
        opus = pd.read_csv(OUT / "opus_read.csv")
        assert (
            len(opus) == audit["rows"] == len(scores) // 2
            and opus.positions.gt(0).all()
        )
        check = opus.merge(
            scores[scores.positions == 64], on=JOIN + ["domain"], validate="one_to_one"
        )
        assert len(check) == len(opus) and check.scalar_x.eq(check.scalar_y).all()
        opus["positions"] = "native"
        report(
            {
                d: summarize(d, opus[opus.domain == d], manifest[d], waveform=True)
                for d in ("ESC", "DESED")
            },
            "opus_summary.json",
        )


if __name__ == "__main__":
    main()
