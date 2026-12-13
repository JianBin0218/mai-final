"""Run from the worktree root. Write predictions separately from policy evaluation."""
import csv
import json
import os
import sys
from collections import defaultdict
from time import perf_counter

import numpy as np
import scipy
import sklearn

from archive import D, HERE, OUT, MODELS, load, digest
from predict import cross_fit, split, METHODS


def run():
    start = perf_counter()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.sched_getaffinity(0) <= set(range(4))
    assert __debug__
    prompts, ids, outcomes, history, holdout = load()
    gains = np.array([[r["delta"] for r in rows] for rows in outcomes]).T
    timing = defaultdict(list)
    records = []
    for repeat in range(20):
        folds = split(ids, repeat)
        pred, cuts = cross_fit(prompts, gains, folds, timing if not repeat else None, repeat == 0)
        for j, m in enumerate(MODELS):
            for i, f in enumerate(folds):
                row = dict(repeat=repeat, fold=f, key=ids[i]["key"], video=ids[i]["video"], model=m)
                row.update({method: pred[method][i, j] for method in METHODS})
                row["threshold80"] = cuts[f, j] if not repeat else ""
                records.append(row)
    path = D / "predictions.csv"
    with path.with_suffix(".part").open("w") as file:
        w = csv.DictWriter(file, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    path.with_suffix(".part").replace(path)
    inputs = [D / p for p in ("PROTOCOL.md", "archive.py", "fit.py", "predict.py")]
    inputs += [HERE / p for p in ("budget_full.json", "frozen.json", "report.json")]
    inputs += [OUT / p for p in ("actions.py", "human_multitopic/holdout.json", "human_multitopic/screen.py")]
    info = dict(inputs={str(p.resolve().relative_to(D.parent)): digest(p) for p in inputs},
                output=digest(path), holdout=holdout, historical=history,
                versions=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                              sklearn=sklearn.__version__))
    (D / "fit.json").write_text(json.dumps(info, indent=2) + "\n")
    times = {m: dict(n=len(t), mean=np.mean(t), median=np.median(t), p95=np.quantile(t, .95))
             for m, t in timing.items()}
    stats = dict(pid=os.getpid(), physical_gpu=None, cpus=sorted(os.sched_getaffinity(0)),
                 cpu_gate_ms=times, fit_script_wall_s=perf_counter() - start, output=info["output"])
    (D / "timing.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    run()
