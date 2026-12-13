"""Recompute numeric study summaries from the committed, per-trial predictions."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--research",
        action="store_true",
        help="also audit the mechanism, reusable archives and waveform controls",
    )
    args = parser.parse_args()
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    commands = [
        ["check_splits.py"],
        ["analyze.py"],
        ["combine_seeds.py"],
        ["query_transfer/analyze_transfer.py"],
        ["query_transfer/category_check.py"],
        ["query_transfer/summarize_readout.py"],
        ["query_transfer/analyze_external.py", "single_clip"],
        ["query_transfer/urban/verify.py"],
        ["query_transfer/analyze_external.py", "urban"],
        ["query_transfer/urban/rank_audit.py"],
        ["query_transfer/polarity/analyze.py"],
        ["query_transfer/routing/analyze.py"],
        ["query_transfer/replication/analyze_replication.py"],
        ["cross_model/analyze.py"],
        ["third_model/compare.py"],
        ["third_model/readout/analyze.py"],
        ["repair/analyze_repair.py"],
        ["repair/fresh_stats.py"],
        ["repair/report.py"],
    ]
    if args.research:
        commands += [
            ["verify_research_sources.py"],
            ["task_pilot/analyze.py"],
            ["confirm/stats.py"],
            ["decision_axis/analyze_axis.py"],
            ["axis_neutral/analyze.py"],
            ["answer_format/measure.py"],
            ["read_length/report_length.py"],
            ["external_route/metrics.py"],
            ["voxtral/verify_gate.py"],
            ["wave_cache/analyze_wave.py"],
            ["native_rate/analyze_rate.py"],
        ]
    for name, *opts in commands:
        subprocess.run(
            [sys.executable, str(ROOT / name), *opts],
            cwd=ROOT.parent,
            env=env,
            check=True,
        )
    if args.research:
        for cohort in ("fresh", "broad"):
            for name in ("split_store/report_store.py", "split_store/cache_control.py"):
                subprocess.run(
                    [sys.executable, str(ROOT / name)],
                    cwd=ROOT.parent,
                    env={**env, "EVENT_STORE_COHORT": cohort},
                    check=True,
                )
    print("Recomputed requested study summaries.")
