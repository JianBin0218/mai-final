"""Deterministic source-level split and route-blind probability and challenge draws."""
from collections import Counter
from hashlib import sha256
import json
import re

from intake import CACHE, OUT, SOUND

SCOPED = re.compile(r"\b(again|still|another|only|else|other|before|after|throughout|whole|when|during|end|beginning|long|times|loud|background|while|music|speaking|talking|saying)\b", re.I)
REFERENCE = re.compile(r"\b(it|that|those|they|them|another|anymore|again|still|which one|what kind|what type|how long|what is said|what did .* say)\b", re.I)


def rank(key):
    return sha256(("avsd-evidence-scope-v1/" + key).encode()).hexdigest()


def draw():
    dialogs = json.loads((CACHE / "CAP.json").read_text())
    mapping = json.loads((CACHE / "dict_charades_mapping.json").read_text())
    videos = {v: k for k, v in mapping.items()}
    partitions = {v: "dev" if int(rank("split/" + videos[v])[:8], 16) % 4 == 0 else "test" for v in dialogs}
    samples = []
    for split in ("dev", "test"):
        used = set()
        for stratum, ndev, ntest in [("probability", 40, 144), ("qualified_sound", 32, 110),
                                    ("other_sound", 22, 70), ("implicit_next", 30, 108)]:
            group = []
            for v, turns in dialogs.items():
                if partitions[v] != split or v in used:
                    continue
                cid = videos[v]
                eligible = []
                prior_sound = False
                last_sound = False
                for i, row in enumerate(turns):
                    q = row["question"]
                    current = bool(SOUND.search(q))
                    if i and (stratum == "probability" or
                              (stratum == "qualified_sound" and current and prior_sound and SCOPED.search(q)) or
                              (stratum == "other_sound" and current and prior_sound and not SCOPED.search(q)) or
                              (stratum == "implicit_next" and not current and last_sound and REFERENCE.search(q))):
                        eligible.append(i)
                    last_sound = current or bool(SOUND.search(row["answer"]))
                    prior_sound |= last_sound
                if eligible:
                    i = min(eligible, key=lambda j: rank(f"turn/{stratum}/{cid}/{j}"))
                    group.append((rank(f"video/{stratum}/{cid}"), v, cid, i))
            selected = sorted(group)[:ndev if split == "dev" else ntest]
            for _, v, cid, i in selected:
                used.add(v)
                samples.append(dict(key=f"{cid}-{i}", video=cid, release_id=v, turn=i,
                                    split=split, stratum=stratum, eligible_sources=len(group),
                                    sampled_sources=len(selected)))
    assert len(samples) == len({r["video"] for r in samples})
    return partitions, samples


def main():
    partitions, records = draw()
    data = dict(source_partition_counts=dict(Counter(partitions.values())), samples=records)
    path = OUT / "sample.json"
    if path.exists():
        assert json.loads(path.read_text()) == data
    else:
        path.write_text(json.dumps(data, indent=2) + "\n")
    print(Counter((r["split"], r["stratum"]) for r in records))


if __name__ == "__main__":
    main()

