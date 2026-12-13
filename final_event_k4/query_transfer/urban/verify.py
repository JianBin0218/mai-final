"""Check source independence and the full Cartesian trial inventory against the audio manifest."""

import csv
import hashlib
import itertools
import json
from pathlib import Path

ROOT = Path("final_event_k4")
U = ROOT / "query_transfer" / "urban"


def load(path):
    return json.loads(path.read_text())


def main():
    groups = load(U / "sources.json")
    excluded = set(load(U / "excluded_parents.json"))
    ids = [s["fsID"] for g in groups for s in g]
    assert len(ids) == len(set(ids)) == 160 and not (set(ids) & excluded)
    for g, rows in enumerate(groups):
        assert {int(r["fold"]) for r in rows} == {1 + g // 4}
        assert len({r["class"] for r in rows}) == 4
        assert all(
            r["salience"] == "1" and float(r["end"]) - float(r["start"]) >= 3.5
            for r in rows
        )
    manifest = load(U / "manifest.json")
    rows = {r["path"]: r for r in manifest}
    assert len(rows) == 320
    for g, db in itertools.product(range(40), (0, 6)):
        cell = [r for r in manifest if r["group"] == g and r["db"] == db]
        assert {tuple(r["bits"]) for r in cell} == set(
            itertools.product((0, 1), repeat=2)
        )
    expected = set(itertools.product(rows, range(2), range(2)))
    for seed in (17, 23, 41):
        seen = {}
        with (U / f"scores-{seed}.csv").open() as f:
            for r in csv.DictReader(f):
                p, t, o = r["path"], int(r["target"]), int(r["layout"])
                c = rows[p]
                assert (
                    int(r["db"]) == c["db"]
                    and int(r["fold"]) == c["fold"]
                    and int(r["group"]) == c["group"]
                )
                assert (
                    r["category"] == c["names"][t]
                    and int(r["truth"]) == c["bits"][t]
                    and int(r["other"]) == c["bits"][1 - t]
                )
                assert (
                    int(r["yes"]) == int((float(r["B"]) > float(r["A"])) == bool(o))
                    and int(r["seed"]) == seed
                )
                bucket = seen.setdefault((r["arm"], r["mode"]), set())
                assert (p, t, o) not in bucket
                bucket.add((p, t, o))
        arms = {("targeted", "matched"), ("targeted", "redirect"), ("blind", "base")}
        if seed == 17:
            arms.update({("full", "base"), ("text", "base")})
        assert set(seen) == arms and all(v == expected for v in seen.values())
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    print(
        f"Verified {len(set(ids))} parents, {len(rows)} mixtures and complete trials across three seeds."
    )
    (U / "verification.json").write_text(
        json.dumps(
            dict(
                parents=len(ids),
                excluded_parent_overlap=0,
                folds=10,
                groups=40,
                waveforms=320,
                protocol_sha256=digest(U / "protocol.txt"),
                manifest_sha256=digest(U / "manifest.json"),
                metadata_sha256=digest(U / "metadata.csv"),
                seed_scores_sha256={
                    s: digest(U / f"scores-{s}.csv") for s in (17, 23, 41)
                },
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
