"""Draw a disjoint, two-known-event confirmation set from locked source inventories."""

import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from urban.prepare_urban import render

Q = Path("final_event_k4/query_transfer")
U = Q / "urban"
OUT = Q / "replication"


def main():
    excluded = set(json.loads((U / "excluded_parents.json").read_text()))
    excluded.update(
        r["fsID"] for g in json.loads((U / "sources.json").read_text()) for r in g
    )
    with (U / "metadata.csv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["fsID"] not in excluded
            and r["salience"] == "1"
            and float(r["end"]) - float(r["start"]) >= 3.5
        ]
    rng = random.Random(2026120902)
    rng.shuffle(rows)
    used = set()
    foils = Counter()
    groups = []
    for fold in range(1, 11):
        sources = [r for r in rows if int(r["fold"]) == fold]
        for _ in range(3):
            available = [r for r in sources if r["fsID"] not in used]
            engine = next((r for r in available if r["class"] == "engine_idling"), None)
            if engine is None:
                break
            dog = next(r for r in available if r["class"] == "dog_bark")
            group = [engine, dog] if len(groups) % 2 == 0 else [dog, engine]
            for _ in range(2):
                candidates = [
                    r
                    for r in available
                    if r["class"] not in {v["class"] for v in group}
                    and r["fsID"] not in {v["fsID"] for v in group}
                ]
                choice = min(candidates, key=lambda r: foils[r["class"]])
                group.append(choice)
                foils[choice["class"]] += 1
            group = [
                dict(r, slot=j)
                for j, r in enumerate((group[0], group[2], group[1], group[3]))
            ]
            groups.append(group)
            used.update(r["fsID"] for r in group)
    assert len(groups) == 28 and len(used) == 112 and not used & excluded
    items = render(groups, root=OUT, levels=(0,))
    assert len(items) == 112 and all(str(OUT) in c["path"] for c in items)
    for name, value in (("manifest", items), ("sources", groups)):
        (OUT / f"{name}.json").write_text(json.dumps(value, indent=2) + "\n")


if __name__ == "__main__":
    main()
