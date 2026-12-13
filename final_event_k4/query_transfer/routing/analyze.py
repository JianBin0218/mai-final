"""Evaluate a deployable two-branch readout on identical event labels and audio."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze_external import ROOT, SEEDS, estimate


def read_trials(seed, domain):
    if domain in ("Urban", "Replication"):
        experiment = "urban" if domain == "Urban" else "replication"
        raw = pd.read_csv(ROOT / experiment / f"scores-{seed}.csv").query("db==0")
        r = raw[
            (raw.arm == "targeted") & (raw["mode"] == "redirect") & raw.ridge.notna()
        ].rename(columns={"category": "target_name"})
        r = r.drop_duplicates(["path", "target_name"]).rename(
            columns={"target_name": "name"}
        )[["path", "name", "ridge", "pool"]]
        return raw.rename(columns={"category": "name"}), r
    parent = ROOT / "results" / str(seed)
    target = pd.read_csv(parent / f"{domain}-targeted.csv")
    blind = pd.read_csv(parent / f"{domain}-blind.csv")
    raw = pd.concat([target, blind]).rename(
        columns={"pred_yes": "yes", "category": "name"}
    )
    r = pd.read_csv(ROOT / "single_clip" / str(seed) / "single_predictions.csv")
    r = r[r.domain == domain].rename(columns={"clip": "path", "target": "name"})
    return raw, r[["path", "name", "ridge", "pool"]]


def evaluate(domain, fixed_memory):
    rows = []
    for seed in SEEDS:
        raw, r = read_trials(seed, domain)
        native = raw[raw.arm == "targeted"].pivot(
            index=["path", "target", "name", "group", "truth", "layout"],
            columns="mode",
            values="yes",
        )
        blind = (
            raw[raw.arm == "blind"]
            .set_index(["path", "target", "name", "group", "truth", "layout"])
            .yes
        )
        trials = (
            native.join(blind.rename("blind_yes"))
            .reset_index()
            .merge(r, on=["path", "name"], validate="many_to_one")
        )
        expected = {"ESC": 252, "DESED": 56, "Urban": 160, "Replication": 224}[domain]
        assert (
            len(trials) == 2 * expected
            and r.shape[0] == expected
            and trials.notna().all().all()
        )
        if fixed_memory:
            # The redirection row for B uses the opposite target A's memory.
            # Look up its matched answer for A on the same recording and layout.
            idkey = ["path", "target", "layout"]
            original = raw[(raw.arm == "targeted") & (raw["mode"] == "matched")][
                idkey + ["truth", "yes", "name"]
            ].copy()
            original["same_correct"] = original.yes.eq(original.truth)
            blind_original = raw[raw.arm == "blind"][idkey + ["truth", "yes"]].copy()
            blind_original["blind_same"] = blind_original.yes.eq(blind_original.truth)
            original = original.merge(
                blind_original[idkey + ["blind_same"]], on=idkey, validate="one_to_one"
            )
            original = original.merge(
                r[["path", "name", "pool"]],
                on=["path", "name"],
                how="left",
                validate="many_to_one",
            )
            original["pooled_same"] = np.where(
                original.pool.notna(), (original.pool > 0).eq(original.truth), np.nan
            )
            original["target"] = 1 - original.target
            trials = trials.merge(
                original[idkey + ["same_correct", "blind_same", "pooled_same"]],
                on=idkey,
                validate="one_to_one",
            )
            assert len(trials) == 2 * expected
            same = trials.same_correct.astype(float)
        else:
            same = trials.matched.eq(trials.truth).astype(float)
        new = trials.redirect.eq(trials.truth).astype(float)
        ridge = (trials.ridge > 0).eq(trials.truth).astype(float)
        trials["routed"] = (same + ridge) / 2
        trials["native"] = (same + new) / 2
        trials["pool_only"] = (trials.pool > 0).eq(trials.truth).astype(float)
        trials["blind"] = trials.blind_yes.eq(trials.truth).astype(float)
        if fixed_memory:
            trials["blind"] = (trials["blind"] + trials.blind_same) / 2
            trials["pool_only"] = (trials["pool_only"] + trials.pooled_same) / 2
        trials["same_plus_guess"] = (same + 0.5) / 2
        trials["seed"] = seed
        if domain in ("Urban", "Replication"):
            groups = raw[["group", "fold"]].drop_duplicates()
            trials = trials.merge(groups, on="group", validate="many_to_one")
        rows.append(trials)
    data = pd.concat(rows)
    metrics = ["routed", "native", "pool_only", "blind", "same_plus_guess"]
    for m in metrics[1:]:
        data["routed_minus_" + m] = data.routed - data[m]
    contrasts = ["routed_minus_" + m for m in metrics[1:]]
    fit_metrics = [m for m in metrics + contrasts if data[m].notna().any()]
    result = dict(
        eligible_clip_events_per_seed=expected,
        pooled_comparable_per_seed=int(data.pool_only.notna().sum() // 6),
        estimates={
            m: estimate(data.dropna(subset=[m]), m, domain in ("Urban", "Replication"))
            for m in fit_metrics
        },
        by_seed=json.loads(
            data.groupby("seed")[metrics].mean().to_json(orient="index")
        ),
    )
    if domain == "Replication":
        result["by_new_event"] = {
            name: {m: estimate(d, m, True) for m in fit_metrics}
            for name, d in data.groupby("name")
        }
    return result


if __name__ == "__main__":
    result = {
        estimand: {
            d: evaluate(d, estimand == "fixed_memory")
            for d in ("ESC", "DESED", "Urban")
        }
        for estimand in ("fixed_memory", "fixed_reader_target")
    }
    (ROOT / "routing" / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for d, v in result["fixed_memory"].items():
        print(d, {k: [round(100 * x, 1) for x in a] for k, a in v["estimates"].items()})
