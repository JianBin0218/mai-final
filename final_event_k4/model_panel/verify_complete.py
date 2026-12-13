"""Check the full planned panel, then build one common ESC scorecard."""

import json
import pandas as pd
from analyze_panel import PANEL, ROOT, NAMES
from analyze import DOMAINS, SEEDS


def main():
    results = json.loads((PANEL / "results.json").read_text())
    gates = pd.read_csv(PANEL / "gates.csv")
    threshold = pd.read_csv(PANEL / "median_calibration.csv")
    raw = pd.read_csv(PANEL / "comparison.csv")
    assert len(gates) == len(NAMES) * 6 and len(threshold) == len(NAMES) * 18
    assert len(raw) == len(NAMES) * len(DOMAINS) * (len(SEEDS) + 2)
    assert not raw.duplicated(["domain", "model", "seed"]).any()
    out = []
    axis_rows = []
    for key, name in NAMES.items():
        dev = json.loads((PANEL / key / "dev_result.json").read_text())
        if key in {"dasheng", "voxtral"}:
            folder = ROOT / ("third_model" if key == "dasheng" else "voxtral")
            orig = json.loads((folder / "dev_result.json").read_text())
            assert dev["development_logits_sha256"] == orig["development_logits_sha256"]
        if key == "qwen":
            pilot = json.loads((ROOT / "task_pilot/analysis.json").read_text())[
                "event/audio"
            ]
            assert (
                dev["single"]["full"] == pilot["accuracy"]["estimate"]
                and dev["paired"]["full"] == pilot["both_correct"]["estimate"]
            )
        for domain in DOMAINS:
            assert name in results[domain]
        esc = results["ESC"][name]
        ranking = gates[
            (gates.model == name)
            & (gates.format == "letters")
            & (gates.metric == "waveform_ranking")
        ].iloc[0]
        literal = threshold[
            (threshold.model == name)
            & (threshold.format == "literal")
            & (threshold.metric == "single")
            & (threshold.domain == "ESC")
        ].iloc[0]
        track = (
            "previous study"
            if key in {"phi", "qwen", "dasheng"}
            else ("gate-positive" if dev["pass"] else "gate-negative exploratory")
        )
        folder = (
            ROOT / "decision_axis" if key in {"qwen", "dasheng"} else PANEL / "axis"
        )
        domains = json.loads((folder / "summary.json").read_text())[key]["domains"]
        for seed in SEEDS:
            assert (folder / key / str(seed) / "audit.json").is_file()
        for domain in ("ESC", "DESED"):
            estimates = domains[domain]["estimates"]
            for metric in (
                "coordinate_accuracy",
                "followup_transplant_minus_sham_toward",
                "followup_transplant_minus_original_toward",
            ):
                value, low, high = estimates[metric]
                axis_rows.append(
                    dict(
                        model=name,
                        domain=domain,
                        metric=metric,
                        estimate=value,
                        low=low,
                        high=high,
                        meets_endpoint=domains[domain]["meets_endpoint"],
                        exploratory=key not in {"qwen", "dasheng", "meralion"},
                    )
                )
        axis = domains["ESC"]["meets_endpoint"]
        axis_shift = domains["ESC"]["estimates"][
            "followup_transplant_minus_sham_toward"
        ][0]
        out.append(
            dict(
                model=name,
                track=track,
                native_gate=dev["pass"],
                dev_single=dev["single"]["full"],
                dev_pair=dev["paired"]["full"],
                dev_waveform_ranking=ranking.full,
                esc_full_pair=esc["full_audio"]["matched_pair"]["estimate"],
                esc_matched_pair=esc["writer"]["matched_pair"]["estimate"],
                esc_redirect_pair=esc["writer"]["redirect_pair"]["estimate"],
                conflict_repeat=esc["writer"]["repeat_conflict"]["estimate"],
                excess_repeat=esc["writer"]["repeat_minus_independent"]["estimate"],
                literal_esc_raw=literal.raw,
                literal_esc_calibrated=literal.adjusted,
                axis_esc_pass=axis,
                axis_esc_shift_vs_sham=axis_shift,
            )
        )
    pd.DataFrame(axis_rows).to_csv(PANEL / "axis_comparison.csv", index=False)
    pd.DataFrame(out).to_csv(PANEL / "scorecard.csv", index=False)
    from outcomes import render

    render()
    print(
        f"Verified {len(NAMES)} checkpoints, {len(raw)} domain/model/seed rows, and both literal transfer domains."
    )


if __name__ == "__main__":
    main()
