"""Recompute parent and content disjointness from frozen study manifests on CPU."""

import json
from pathlib import Path

ROOT = Path("final_event_k4")


def main():
    groups = json.loads((ROOT / "groups.json").read_text())
    exclusions = json.loads((ROOT / "split_exclusions.json").read_text())
    parent = {}
    hashes = {}
    for split, block in groups.items():
        sources = [s for g in block for s in g]
        parent[split] = {s["src_file"] for s in sources}
        hashes[split] = {s["sha256"] for s in sources}
        assert len(parent[split]) == len(hashes[split]) == len(sources)
    assert len(parent["train"]) == 192 and len(parent["test"]) == 128
    assert not (parent["train"] & parent["test"] or hashes["train"] & hashes["test"])
    assert not (
        (parent["train"] | parent["test"]) & set(exclusions["development_parent_ids"])
    )
    assert not (
        (hashes["train"] | hashes["test"]) & set(exclusions["development_hashes"])
    )
    assert not (parent["test"] & set(exclusions["known_prior_parent_ids"]))
    q = ROOT / "query_transfer"
    urban = {
        s["fsID"]
        for g in json.loads((q / "urban" / "sources.json").read_text())
        for s in g
    }
    assert len(urban) == 160 and not urban & (
        parent["train"] | parent["test"] | set(exclusions["development_parent_ids"])
    )
    replication = {s["fsID"] for g in json.loads((q/"replication"/"sources.json").read_text()) for s in g}
    assert len(replication)==112 and not replication & (urban|parent["train"]|parent["test"]|set(exclusions["development_parent_ids"]))
    domestic = json.loads((q / "manifest.json").read_text())["DESED"]
    video = {Path(r["path"]).stem.rsplit("_", 2)[0] for r in domestic}
    assert len(video) == 128 and not video & set(
        json.loads((q / "excluded_videos.json").read_text())
    )
    print(
        "Verified ESC training, test and development exclusions, urban parents and domestic video IDs."
    )


if __name__ == "__main__":
    main()
