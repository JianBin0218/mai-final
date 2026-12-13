"""Post-hoc single-class transfer audit on the primary urban mixtures with no refitting."""

import json
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze_external import ROOT, SEEDS


def main():
    data = pd.concat([pd.read_csv(ROOT / "urban" / f"scores-{s}.csv") for s in SEEDS])
    subset = data.query(
        "db==0 and arm=='targeted' and mode=='redirect' and layout==0"
    ).dropna(subset=["ridge"])
    result = {}
    for label, d in subset.groupby("category"):
        vals = {}
        keys = ["seed", "group", "other"]
        for method in ("ridge", "pool"):
            pair = d.pivot(index=keys, columns="truth", values=method)
            assert pair.notna().all().all()
            margin = pair[1] - pair[0]
            pred = d[method] > 0
            vals[method] = dict(
                rank=float(((margin > 0) + 0.5 * (margin == 0)).mean()),
                sensitivity=float(pred[d.truth == 1].mean()),
                specificity=float((~pred[d.truth == 0]).mean()),
            )
        result[label] = dict(
            groups=d.group.nunique(), pairs_per_seed=len(pair) // 3, **vals
        )
    (ROOT / "urban" / "rank_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
