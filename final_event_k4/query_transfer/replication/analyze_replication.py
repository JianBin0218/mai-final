"""Audit the independent two-event replication and score both readers on every memory."""

import json
import sys
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replication.inputs import verify
from routing.analyze import evaluate
from analyze_external import ROOT, SEEDS

OUT = ROOT / "replication"


def main():
    verify()
    banned = set(json.loads((ROOT / "urban" / "excluded_parents.json").read_text()))
    banned.update(
        x["fsID"]
        for g in json.loads((ROOT / "urban" / "sources.json").read_text())
        for x in g
    )
    groups = json.loads((OUT / "sources.json").read_text())
    parents = [s["fsID"] for g in groups for s in g]
    assert len(parents) == len(set(parents)) == 112 and not banned.intersection(parents)
    manifest = json.loads((OUT / "manifest.json").read_text())
    assert {c["db"] for c in manifest} == {0}
    assert len(manifest) == 112
    for g, sources in enumerate(groups):
        assert len({s["class"] for s in sources}) == 4 and {
            sources[i]["class"] for i in (0, 2)
        } == {"dog_bark", "engine_idling"}
        rows = [c for c in manifest if c["group"] == g]
        assert {tuple(c["bits"]) for c in rows} == set(product((0, 1), repeat=2))
        assert all(
            c["names"] == [sources[i]["class"] for i in (0, 2)]
            and c["fold"] == int(sources[0]["fold"])
            for c in rows
        )
    assert sum(int(g[0]["fold"]) == 10 for g in groups) == 1
    expected = {
        (
            c["path"],
            c["group"],
            c["fold"],
            i,
            c["names"][i],
            c["bits"][i],
            c["bits"][1 - i],
            o,
        )
        for c in manifest
        for i, o in product((0, 1), repeat=2)
    }
    cols = ["path", "group", "fold", "target", "category", "truth", "other", "layout"]
    for seed in SEEDS:
        df = pd.read_csv(OUT / f"scores-{seed}.csv")
        assert df.seed.eq(seed).all() and df.db.eq(0).all()
        assert (
            np.isfinite(df[["A", "B"]]).all().all()
            and df.yes.eq((df.B > df.A) == df.layout.astype(bool)).all()
        )
        assert not df.duplicated(["arm", "mode"] + cols).any()
        for (arm, mode), d in df.groupby(["arm", "mode"]):
            assert set(d[cols].itertuples(index=False, name=None)) == expected
            if mode == "redirect":
                assert np.isfinite(d[["ridge", "midpoint", "pool"]]).all().all()
                assert (
                    d.groupby(["path", "target"])[["ridge", "pool"]]
                    .nunique()
                    .eq(1)
                    .all()
                    .all()
                )
    result = evaluate("Replication", True)
    result.update(
        unique_parents=len(parents),
        source_quartets=len(groups),
        recordings=len(manifest),
    )
    (OUT / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print({m: [round(100 * a, 1) for a in v] for m, v in result["estimates"].items()})


if __name__ == "__main__":
    main()
