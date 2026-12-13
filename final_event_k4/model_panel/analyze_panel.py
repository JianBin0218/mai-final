"""Rebuild common cross-model contrasts and validate raw trial identities."""

import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path("final_event_k4")
PANEL = ROOT / "model_panel"
sys.path.insert(0, str((ROOT / "cross_model").resolve()))
from analyze import SEEDS, DOMAINS, group_scores, ci

sys.path.insert(0, str((ROOT / "third_model").resolve()))
from gate import gate_statistics

sys.path.insert(0, str((ROOT / "decision_axis").resolve()))
from analyze_axis import main as axis_summary

NAMES = {
    "qwen": "Qwen2-Audio",
    "phi": "Phi-4-multimodal",
    "dasheng": "MiDashengLM-7B",
    "voxtral": "Voxtral-Mini-3B-2507",
    "meralion": "MERaLiON-2-3B",
    "salmonn": "SALMONN-7B",
    "ultravox": "Ultravox-v0.5-1B",
    "granite": "Granite-Speech-3.3-2B",
    "gemma3n": "Gemma-3n-E4B-it",
}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def waveform_ranking(path):
    """Rank the complementary waveforms under exactly the same prompt."""
    raw = pd.read_csv(path / "dev_scores.csv")
    raw["margin"] = raw.A - raw.B
    paired = raw.pivot(index=["group", "pair", "mode"], columns="gold", values="margin")
    delta = paired[0] - paired[1]
    scores = (
        ((delta > 0).astype(float) + 0.5 * (delta == 0))
        .groupby(["group", "mode"])
        .mean()
        .unstack()
    )
    assert scores.shape == (32, 2) and (scores.text == 0.5).all()
    gain = (scores.full - scores.text).to_numpy()
    ix = np.random.default_rng(20261208).integers(0, 32, (10000, 32))
    lo, hi = np.quantile(gain[ix].mean(1), [0.025, 0.975])
    return dict(
        full=scores.full.mean(),
        text=scores.text.mean(),
        gain=gain.mean(),
        low=lo,
        high=hi,
    )


def text_calibration(path):
    raw = pd.read_csv(path / "dev_scores.csv")
    raw["margin"] = raw.A - raw.B
    paired = raw.pivot(
        index=["group", "pair", "gold"], columns="mode", values="margin"
    ).reset_index()
    assert len(paired) == 256
    paired["raw"] = (paired.full < 0) == paired.gold
    paired["calibrated"] = (paired.full - paired.text < 0) == paired.gold
    by_question = paired.groupby(["group", "pair"])[["raw", "calibrated"]].all()
    out = {}
    ix = np.random.default_rng(20261208).integers(0, 32, (10000, 32))
    for metric, g in (
        ("single", paired.groupby("group")[["raw", "calibrated"]].mean()),
        ("paired", by_question.groupby("group").mean()),
    ):
        contrast = (g.calibrated - g.raw).to_numpy()
        lo, hi = np.quantile(contrast[ix].mean(1), [0.025, 0.975])
        out[metric] = dict(
            raw=g.raw.mean(),
            calibrated=g.calibrated.mean(),
            gain=contrast.mean(),
            low=lo,
            high=hi,
        )
    return out


def report():
    results = json.loads((ROOT / "third_model/results.json").read_text())
    table = pd.read_csv(ROOT / "third_model/comparison.csv")
    rows, gates, causal, contrasts = [], [], [], []
    calibrated = []
    for key, title in NAMES.items():
        folder = PANEL / key
        if not (folder / "dev_result.json").is_file():
            continue
        for kind, path in (("letters", folder), ("literal", folder / "literal")):
            if not (path / "dev_result.json").exists():
                continue
            old = json.loads((path / "dev_result.json").read_text())
            assert old == gate_statistics(path, ROOT / "third_model/pairs.json")
            for m, v in text_calibration(path).items():
                calibrated.append(dict(model=title, format=kind, metric=m, **v))
            measures = {
                "paired": old["paired"],
                "single": old["single"],
                "waveform_ranking": waveform_ranking(path),
            }
            for metric, values in measures.items():
                gates.append(
                    dict(
                        model=title,
                        format=kind,
                        metric=metric,
                        pass_letters=old["pass"] if kind == "letters" else None,
                        **values,
                    )
                )
        if (
            not all((folder / str(s) / "writer.csv").exists() for s in SEEDS)
            or not (folder / "17/full.csv").exists()
        ):
            continue
        track = (
            "gate-positive"
            if json.loads((folder / "dev_result.json").read_text())["pass"]
            else "gate-negative exploratory"
        )
        frames = {}
        full = pd.read_csv(folder / "17/full.csv")
        assert len(full) == 688 * 4
        for s in SEEDS:
            src = folder / str(s)
            r = json.loads((src / "run.json").read_text())
            qdir = ROOT if s == 17 else ROOT / f"seed-{s}"
            q = json.loads((qdir / "run.json").read_text())
            assert (
                r["k"],
                r["seed"],
                r["verified_waveforms"],
                r["training"]["steps"],
            ) == (4, s, 880, 384)
            assert r["schedule_sha256"] == q["schedule_sha256"] and r["training"][
                "checkpoint_sha256"
            ] == digest(src / "question.pt")
            assert (
                r["protocol_sha256"] == digest(folder / "protocol.txt")
                and r["revision"]
                == json.loads((folder / "files.json").read_text())["revision"]
            )
            frames[s] = pd.read_csv(src / "writer.csv")
            assert len(frames[s]) == 688 * 8 and set(frames[s].dataset) == set(DOMAINS)
        for domain in DOMAINS:
            groups = []
            for s, raw in frames.items():
                g = group_scores(
                    title, s, domain, False, raw=raw[raw.dataset == domain]
                )
                groups.append(g)
                rows.append(
                    dict(
                        domain=domain, model=title, track=track, seed=str(s), **g.mean()
                    )
                )
            avg = sum(groups) / len(groups)
            avg["matched_minus_redirect"] = avg.matched_pair - avg.redirect_pair
            control = group_scores(
                title, 17, domain, True, raw=full[full.dataset == domain]
            )
            rows.append(
                dict(domain=domain, model=title, track=track, seed="mean", **avg.mean())
            )
            rows.append(
                dict(
                    domain=domain,
                    model=title,
                    track=track,
                    seed="full_audio",
                    **control.mean(),
                )
            )
            results[domain][title] = dict(
                writer=ci(avg, domain), full_audio=ci(control, domain)
            )
        if all((PANEL / "axis" / key / str(s) / "audit.json").exists() for s in SEEDS):
            causal.append(key)
            endpoints = [
                "matched_pair",
                "redirect_pair",
                "repeat_conflict",
                "repeat_minus_independent",
            ]
            qwen = sum(
                group_scores("Qwen2-Audio", s, domain, False) for s in SEEDS
            ) / len(SEEDS)
            for comparator, reference in (
                ("its full audio", control),
                ("Qwen2-Audio writer", qwen),
            ):
                differences = avg[endpoints] - reference[endpoints]
                assert differences.notna().all().all()
                for metric, interval in ci(differences, domain).items():
                    contrasts.append(
                        dict(
                            domain=domain,
                            model=title,
                            comparator=comparator,
                            track=track,
                            metric=metric,
                            **interval,
                        )
                    )
    if contrasts:
        pd.DataFrame(contrasts).to_csv(PANEL / "paired_contrasts.csv", index=False)
    if all((PANEL / "axis" / "phi" / str(s) / "audit.json").exists() for s in SEEDS):
        causal.append("phi")
    if causal:
        axis_summary(causal, PANEL / "axis", True)
    table["track"] = "previously evaluated"
    pd.concat([table, pd.DataFrame(rows)], ignore_index=True).to_csv(
        PANEL / "comparison.csv", index=False
    )
    pd.DataFrame(calibrated).to_csv(PANEL / "calibration.csv", index=False)
    pd.DataFrame(gates).to_csv(PANEL / "gates.csv", index=False)
    (PANEL / "results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    report()
