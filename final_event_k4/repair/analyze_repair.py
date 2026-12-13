"""Paired group-level estimates for the prespecified side-specific comparisons."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("final_event_k4")
OUT = ROOT / "repair"
sys.path.insert(0, str((ROOT / "cross_model").resolve()))
from analyze import DOMAINS, SEEDS, group_scores, ci


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    raw = {}
    for model in ("qwen", "dasheng"):
        for seed in SEEDS:
            d = OUT / model / str(seed)
            md = [
                json.loads((d / f"{s}.json").read_text()) for s in ("writer", "reader")
            ]
            for s, m in zip(("writer", "reader"), md):
                assert (
                    m["model"],
                    m["seed"],
                    m["side"],
                    m["protocol"],
                    m["checkpoint"],
                ) == (model, seed, s, sha(OUT / "protocol.txt"), sha(d / f"{s}.pt"))
            for k in ("source", "steps", "schedule", "parameters", "layers"):
                assert md[0][k] == md[1][k]
            f = pd.read_csv(d / "scores.csv")
            assert len(f) == 3 * 688 * 8
            pivot = f.pivot(
                index=["dataset", "path", "target", "mode", "layout"],
                columns="arm",
                values="latent_hash",
            )
            assert pivot.original.eq(pivot.reader).all()
            raw[model, seed] = f
    summary = {}
    flat = []
    for domain in DOMAINS:
        block = {}
        side_contrasts = {}
        for model in ("qwen", "dasheng"):
            means = {}
            for side in ("original", "writer", "reader"):
                frames = []
                for seed in SEEDS:
                    f = raw[model, seed]
                    g = group_scores(
                        model,
                        seed,
                        domain,
                        False,
                        raw=f[(f.dataset == domain) & (f.arm == side)],
                    )
                    g["mixed_pair"] = (g.matched_pair + g.redirect_pair) / 2
                    frames.append(g)
                    flat.append(
                        dict(
                            model=model,
                            seed=seed,
                            dataset=domain,
                            arm=side,
                            **g.mean().to_dict(),
                        )
                    )
                means[side] = sum(frames) / len(frames)
                flat.append(
                    dict(
                        model=model,
                        seed="mean",
                        dataset=domain,
                        arm=side,
                        **means[side].mean().to_dict(),
                    )
                )
            block[model] = {s: ci(m, domain) for s, m in means.items()}
            for s in ("reader", "writer"):
                res = ci(means[s] - means["original"], domain)
                res["passes_joint_endpoint"] = (
                    res["matched_pair"]["low"] >= -0.05
                    and res["redirect_pair"]["low"] > 0
                )
                block[model][s + "_minus_original"] = res
            side_contrasts[model] = means["reader"] - means["writer"]
            block[model]["reader_minus_writer"] = ci(side_contrasts[model], domain)
        block["Qwen_minus_MiDasheng_reader_preference"] = ci(
            side_contrasts["qwen"] - side_contrasts["dasheng"], domain
        )
        summary[domain] = block
    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    pd.DataFrame(flat).to_csv(OUT / "by_seed.csv", index=False)
    print(
        "Verified paired trials, seed schedules, checkpoints and the unchanged reader-only memory."
    )
    for m in ("qwen", "dasheng"):
        print(
            m,
            [
                (
                    s,
                    *(
                        round(100 * summary["ESC"][m][s][k]["estimate"], 1)
                        for k in ("matched_pair", "redirect_pair", "repeat")
                    ),
                )
                for s in ("original", "writer", "reader")
            ],
        )


if __name__ == "__main__":
    main()
