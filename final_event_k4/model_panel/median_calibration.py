"""A fixed median from separate recordings tests whether answer thresholds transfer."""

import json
import numpy as np
import pandas as pd

from analyze_panel import PANEL, ROOT, NAMES, digest
from analyze import DOMAINS, group_scores, scores, ci


def development(folder, pairs):
    raw = pd.read_csv(folder / "dev_scores.csv").query("mode == 'full'").copy()
    assert len(raw) == 256
    raw["layout"] = [int(pairs[i]["options"][0] == "no") for i in raw.pair]
    raw["margin"] = raw.A - raw.B
    raw["raw"] = (raw.margin < 0) == raw.gold
    ref = raw.groupby("layout").margin.median()
    for group, subset in raw.groupby("group"):
        threshold = raw[raw.group != group].groupby("layout").margin.median()
        raw.loc[subset.index, "adjusted"] = (
            (subset.margin < subset.layout.map(threshold)) == subset.gold
        ).astype(float)
    assert raw.adjusted.notna().all()
    both = (
        raw.groupby(["group", "pair"])[["raw", "adjusted"]]
        .all()
        .groupby("group")
        .mean()
    )
    ix = np.random.default_rng(20261208).integers(0, 32, (10000, 32))
    out = []
    for metric, g in (
        ("single", raw.groupby("group")[["raw", "adjusted"]].mean()),
        ("paired", both),
    ):
        gain = (g.adjusted - g.raw).to_numpy()
        lo, hi = np.quantile(gain[ix].mean(1), [0.025, 0.975])
        out.append(
            dict(
                domain="dev-LOSO",
                metric=metric,
                raw=g.raw.mean(),
                adjusted=g.adjusted.mean(),
                gain=gain.mean(),
                low=lo,
                high=hi,
            )
        )
    return out, ref


def full_table(key, title, domain):
    if key in {"qwen", "phi"}:
        return scores(title, 17, domain, True).copy()
    folder = ROOT / "third_model" if key == "dasheng" else PANEL / key
    path = folder / "17/full.csv"
    if not path.exists():
        return None
    d = pd.read_csv(path)
    assert len(d) == 688 * 4
    return d[d.dataset == domain].copy()


def literal_transfer(folder, threshold):
    file = folder / "literal_test.csv"
    audit = json.loads((folder / "literal_test_audit.json").read_text())
    manifest = ROOT / "query_transfer/manifest.json"
    assert (
        audit["manifest"] == digest(manifest)
        and audit["scores"] == digest(file)
        and audit["protocol"] == digest(PANEL / "diagnostics.txt")
    )
    sets = json.loads(manifest.read_text())
    expected = {
        (d, c["group"], c["path"], t, c["bits"][t], c["bits"][1 - t])
        for d in ("ESC", "DESED")
        for c in sets[d]
        for t in (0, 1)
    }
    df = pd.read_csv(file)
    cols = ["domain", "group", "path", "target", "truth", "other"]
    assert (
        set(df[cols].itertuples(index=False, name=None)) == expected
        and len(df) == len(expected) == 512
    )
    assert np.isfinite(df[["yes", "no"]]).all().all()
    margin = df.yes - df.no
    df["raw"] = (margin >= 0) == df.truth
    df["adjusted"] = (margin >= threshold) == df.truth
    df["tie_raw"] = margin == 0
    df["tie_adjusted"] = margin == threshold
    out = []
    for domain, block in df.groupby("domain"):
        pairs = block.groupby(["group", "target", "other"])
        assert pairs.size().eq(2).all() and pairs.truth.nunique().eq(2).all()
        both = pairs[["raw", "adjusted"]].all().groupby("group").mean()
        single = block.groupby("group")[["raw", "adjusted"]].mean()
        for metric, g in (("single", single), ("paired", both)):
            est = ci((g.adjusted - g.raw).to_frame("gain"), domain)["gain"]
            out.append(
                dict(
                    domain=domain,
                    metric=metric,
                    raw=g.raw.mean(),
                    adjusted=g.adjusted.mean(),
                    gain=est["estimate"],
                    low=est["low"],
                    high=est["high"],
                    ties_raw=int(block.tie_raw.sum()),
                    ties_adjusted=int(block.tie_adjusted.sum()),
                    threshold=threshold,
                )
            )
    return out


def report():
    pairs = json.loads((ROOT / "third_model/pairs.json").read_text())
    rows = []
    for key, title in NAMES.items():
        for kind, folder in (
            ("letters", PANEL / key),
            ("literal", PANEL / key / "literal"),
        ):
            if not (folder / "audit.json").exists():
                continue
            out, threshold = development(folder, pairs)
            if kind == "literal" and (PANEL / key / "literal_test_audit.json").exists():
                out.extend(literal_transfer(PANEL / key, float(threshold.loc[0])))
            if kind == "letters":
                for domain in DOMAINS:
                    raw = full_table(key, title, domain)
                    if raw is None:
                        continue
                    old = group_scores(title, 17, domain, True, raw=raw)
                    new = raw.copy()
                    new.A = new.A - new.layout.map(threshold)
                    new.pred_yes = (new.B > new.A) == new.layout.astype(bool)
                    shifted = group_scores(title, 17, domain, True, raw=new)
                    stats = ci(shifted - old, domain)
                    for col, metric in (
                        ("matched_accuracy", "single"),
                        ("matched_pair", "paired"),
                    ):
                        v = stats[col]
                        out.append(
                            dict(
                                domain=domain,
                                metric=metric,
                                raw=old[col].mean(),
                                adjusted=shifted[col].mean(),
                                gain=v["estimate"],
                                low=v["low"],
                                high=v["high"],
                            )
                        )
            rows.extend(dict(model=title, format=kind, **r) for r in out)
    pd.DataFrame(rows).to_csv(PANEL / "median_calibration.csv", index=False)


if __name__ == "__main__":
    report()
