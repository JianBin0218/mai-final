"""Check late-study manifests against source labels, waveform bytes and training exclusions."""

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path("final_event_k4")


def read(path):
    return json.loads((ROOT / path).read_text())


def verify(path, expected):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected, path


def main():
    fsd_meta = ROOT / "cache/confirm"
    with (fsd_meta / "eval.csv").open() as f:
        labels = {r["fname"]: set(r["labels"].split(",")) for r in csv.DictReader(f)}
    users = json.loads((fsd_meta / "eval_clips_info_FSD50K.json").read_text())
    sources = read("groups.json")
    banned = {
        str(s["src_file"]) for groups in sources.values() for g in groups for s in g
    }
    banned.update(read("split_exclusions.json")["development_parent_ids"])
    banned.update(read("query_transfer/urban/excluded_parents.json"))
    for study in ("urban", "replication"):
        banned.update(
            str(s["fsID"])
            for g in read(f"query_transfer/{study}/sources.json")
            for s in g
        )
    used_users = set()
    used_hashes = set()
    n = 0
    for study in ("confirm", "read_length", "split_store"):
        split = read(f"{study}/manifest.json")
        assert len(split["dev"]) == 48 and len(split["test"]) == 144
        assert not {c["group"] for c in split["dev"]} & {
            c["group"] for c in split["test"]
        }
        for subset in split.values():
            groups = {}
            for c in subset:
                k = c["id"]
                user = c["uploader"]
                h = c["sha256"]
                assert (
                    k not in banned and user not in used_users and h not in used_hashes
                )
                assert user == users[k]["uploader"]
                assert (c["wlabel"] in labels[k], c["tlabel"] in labels[k]) == (
                    c["old"],
                    c["new"],
                )
                verify(c["path"], h)
                banned.add(k)
                used_users.add(user)
                used_hashes.add(h)
                n += 1
                groups.setdefault(c["group"], []).append(c)
            for block in groups.values():
                assert len(block) == 4 and {(c["old"], c["new"]) for c in block} == {
                    (0, 0),
                    (1, 0),
                    (0, 1),
                    (1, 1),
                }
                assert len({(c["writer"], c["followup"]) for c in block}) == 1
    orig = read("query_transfer/manifest.json")["DESED"]
    external = read("external_route/manifest.json")
    assert len(external["dev"]) == 32 and len(external["test"]) == 96
    assert not {c["group"] for c in external["dev"]} & {
        c["group"] for c in external["test"]
    }
    clips = external["dev"] + external["test"]
    by_path = {c["path"]: c for c in orig}
    assert len({c["id"].rsplit("_", 2)[0] for c in clips}) == 128
    for c in clips:
        assert all(c[k] == v for k, v in by_path[c["path"]].items())
        verify(c["path"], c["sha256"])
    print(
        f"Verified {n} FSD label, uploader and waveform records across disjoint cohorts, plus 128 DESED source recordings."
    )


if __name__ == "__main__":
    main()
