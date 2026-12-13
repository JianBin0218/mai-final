"""Paired accuracy changes and reader time for the published fixed read decisions."""
from collections import defaultdict
from statistics import mean

from study import HERE, MODELS, digest, read, write_fixed
from component_contrasts import ci


def run():
    report = read(HERE / "report.json")
    frozen = read(HERE / "frozen.json")
    budget = read(HERE / "budget_full.json")
    assert budget["full_archive"] == digest(HERE / "report.json")
    result = {}
    for model in MODELS:
        rows = report["rows"][model]
        assert rows.keys() == frozen["rows"].keys()
        assert len({r["video"] for r in frozen["rows"].values()}) == len(rows)
        direct_ms, routed_ms = [], []
        changes = {base: defaultdict(list) for base in ("direct", "deployed")}
        for key in sorted(rows):
            row = rows[key]
            direct = row["arms"]["aligned"]
            chosen = direct if row["route_read"] else row["arms"]["text"]
            for base, score in (("direct", direct["full"]), ("deployed", row["route_full"])):
                changes[base][row["stratum"]].append(chosen["full"] - score)
            direct_ms.append(direct["ms"])
            routed_ms.append(chosen["ms"])
        expected = budget["groups"][model]["all"]["matched"]
        assert abs(mean(routed_ms) - expected["reader_ms"]) < 1e-6
        pairs = {}
        for base, groups in changes.items():
            delta = [d for block in groups.values() for d in block]
            baseline = expected["audio" if base == "direct" else "original"]
            assert sum(delta) == expected["selected"] - baseline
            pairs[base] = dict(n=len(delta), gain=delta.count(1), loss=delta.count(-1),
                               difference=mean(delta), interval=list(ci(groups)))
        result[model] = dict(comparisons=pairs, direct_reader_ms=mean(direct_ms),
                             selected_reader_ms=mean(routed_ms))
    write_fixed(HERE / "paired_budget.json", dict(
        report=digest(HERE / "report.json"), budget=digest(HERE / "budget_full.json"),
        script=digest(HERE / "paired_budget.py"), models=result,
        note="10,000 paired recording bootstrap resamples within original sampling strata; "
             "intervals describe this selected cohort. Reader calls only, excluding routing, "
             "writing, and scheduling. Model results share the same recordings."
    ))


if __name__ == "__main__":
    run()
