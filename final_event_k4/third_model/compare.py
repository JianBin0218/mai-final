"""Audit raw predictions and compare all backbones on the same recording groups."""

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from gate import gate_statistics

ROOT = Path("final_event_k4")
OUT = ROOT / "third_model"
sys.path.insert(0, str((ROOT / "cross_model").resolve()))
from analyze import DOMAINS, MODELS, SEEDS, ci, group_scores, manifest

THIRD = "MiDashengLM-7B"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert gate_statistics()["pass"]
    writer = {}
    for seed in SEEDS:
        path = OUT / str(seed)
        r = json.loads((path / "run.json").read_text())
        original = ROOT if seed == 17 else ROOT / f"seed-{seed}"
        q = json.loads((original / "run.json").read_text())
        assert r["k"] == 4 and r["seed"] == seed and r["verified_waveforms"] == 880
        assert (
            r["schedule_sha256"] == q["schedule_sha256"]
            and r["training"]["steps"] == 384
        )
        assert r["protocol_sha256"] == sha(OUT / "protocol.txt")
        assert r["training"]["checkpoint_sha256"] == sha(path / "question.pt")
        writer[seed] = pd.read_csv(path / "writer.csv")
        assert len(writer[seed]) == 688 * 8 and set(writer[seed].dataset) == set(
            DOMAINS
        )
    full = pd.read_csv(OUT / "17/full.csv")
    assert len(full) == 688 * 4
    summary, flat = {}, []
    for domain in DOMAINS:
        block, groups = {}, {}
        for model in [*MODELS, THIRD]:
            frames = []
            for seed in SEEDS:
                raw = (
                    writer[seed].loc[writer[seed].dataset == domain]
                    if model == THIRD
                    else None
                )
                g = group_scores(model, seed, domain, False, raw=raw)
                flat.append(dict(domain=domain, model=model, seed=seed, **g.mean()))
                frames.append(g)
            avg = sum(frames) / len(frames)
            groups[model] = avg
            avg["matched_minus_redirect"] = avg.matched_pair - avg.redirect_pair
            raw = full.loc[full.dataset == domain] if model == THIRD else None
            control = group_scores(model, 17, domain, True, raw=raw)
            block[model] = dict(writer=ci(avg, domain), full_audio=ci(control, domain))
            flat.append(dict(domain=domain, model=model, seed="mean", **avg.mean()))
            flat.append(
                dict(domain=domain, model=model, seed="full_audio", **control.mean())
            )
        for other in MODELS:
            block[f"{THIRD} minus {other}"] = ci(groups[THIRD] - groups[other], domain)
        block["recordings"] = len(manifest(domain))
        summary[domain] = block
    (OUT / "results.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    pd.DataFrame(flat).to_csv(OUT / "comparison.csv", index=False)
    print(
        "Verified all trial keys, gold labels, logits, writer assignments, same-latent hashes and matched schedules."
    )


if __name__ == "__main__":
    main()
