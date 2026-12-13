"""Select prospective DESED follow-ups using annotations only and restore their audio."""

import argparse
import csv
import hashlib
import itertools
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen

import pyarrow.parquet as pq

ROOT = Path("final_event_k4")
OUT = ROOT / "repair"
Q = ROOT / "query_transfer"
CACHE = ROOT / "cache/repair_fresh"
SEED = 20261210


def video(name):
    return Path(name).stem.rsplit("_", 2)[0]


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(local=None):
    prov = json.loads((Q / "provenance.json").read_text())
    new = CACHE / "public.tsv"
    CACHE.mkdir(exist_ok=True, parents=True)
    if not new.exists():
        if local:
            shutil.copyfile(local, new)
        else:
            with urlopen(
                prov["strong_labels"]["upstream"].replace("/blob/", "/resolve/"),
                timeout=40,
            ) as f:
                new.write_bytes(f.read())
    assert sha(new) == prov["strong_labels"]["sha256"]
    original = json.loads((Q / "manifest.json").read_text())["DESED"]
    stems = {n: s for c in original for n, s in zip(c["names"], c["stems"])}
    train_stems = {
        q["stem"]
        for c in json.loads((ROOT / "clips.json").read_text())["train"]
        for q in c["questions"]
    }
    seen = sorted(n for n, s in stems.items() if s in train_stems)
    untrained = sorted(set(stems) - set(seen))
    used = set(json.loads((Q / "excluded_videos.json").read_text())) | {
        video(c["path"]) for c in original
    }
    files = set()
    shards = []
    for name, h in prov["recordings"]["files"].items():
        p = ROOT / "cache/desed" / name
        assert sha(p) == h
        shards.append(p)
        files.update(
            Path(s).stem + ".wav"
            for s in pq.ParquetFile(p)
            .read(columns=["file"], use_threads=False)["file"]
            .to_pylist()
        )
    inventory = defaultdict(lambda: defaultdict(list))
    with new.open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            n = r["filename"]
            label = r["event_label"]
            if n in files and video(n) not in used and label in stems:
                inventory[n][label].append((float(r["onset"]), float(r["offset"])))
    rng = random.Random(SEED)
    clock = []
    for n, labs in sorted(inventory.items()):
        candidates = [
            (a, b)
            for a, b in itertools.permutations(sorted(labs), 2)
            if max(t[1] for t in labs[a]) + 0.25 <= min(t[0] for t in labs[b])
        ]
        if candidates:
            clock.append((n, rng.choice(candidates)))
    rng.shuffle(clock)
    times = []
    for n, (a, b) in clock:
        if video(n) in used:
            continue
        used.add(video(n))
        i = len(times)
        w = rng.choice(
            sorted(inventory[n]) if i % 2 else sorted(set(stems) - set(inventory[n]))
        )

        def event(k):
            return stems[k].removeprefix("Can you hear ").removesuffix("?")

        qs = [
            f"Does the sound of {event(first)} end before the sound of {event(second)} begins?"
            for first, second in [(a, b), (b, a)]
        ]
        times.append(
            dict(
                group=i,
                path=str(CACHE / n),
                video=video(n),
                writer=stems[w],
                writer_truth=i % 2,
                queries=qs,
                truth=[1, 0],
                categories=[a, b],
            )
        )
    groups = []
    freq = Counter()
    for group in range(32):
        options = []
        for w, t in itertools.product(seen, untrained):
            cells = defaultdict(list)
            for n, labs in sorted(inventory.items()):
                if video(n) not in used:
                    cells[int(w in labs), int(t in labs)].append(n)
            if len(cells) < 4:
                continue
            chosen = {}
            for bits, opts in sorted(cells.items(), key=lambda p: (len(p[1]), p[0])):
                avail = [
                    n
                    for n in opts
                    if video(n) not in {video(f) for f in chosen.values()}
                ]
                if not avail:
                    break
                chosen[bits] = rng.choice(avail)
            if len(chosen) == 4:
                options.append((freq[t], rng.random(), w, t, chosen))
        if not options:
            break
        _, _, w, t, chosen = min(options)
        freq[t] += 1
        g = []
        for (old, y), n in sorted(chosen.items()):
            used.add(video(n))
            g.append(
                dict(
                    group=group,
                    path=str(CACHE / n),
                    video=video(n),
                    writer=stems[w],
                    writer_truth=old,
                    queries=[stems[t]],
                    truth=[y],
                    categories=[w, t],
                )
            )
        groups.append(g)
    assert len(times) >= 12 and len(groups) >= 6, (len(times), len(groups))
    rng.shuffle(groups)
    cut = max(3, len(groups) // 3)
    # Keep neighboring videos together so that both splits contain both writer polarities.
    result = {
        "time": {
            k: [c for i, c in enumerate(times) if ((i // 2) % 2 == 0) == (k == "dev")]
            for k in ("dev", "test")
        },
        "identity": {"dev": sum(groups[:cut], []), "test": sum(groups[cut:], [])},
    }
    items = [c for v in result.values() for split in v.values() for c in split]
    assert len({r["video"] for r in items}) == len(items)
    mapping = {Path(c["path"]).name: c for c in items}
    for shard in shards:
        for batch in pq.ParquetFile(shard).iter_batches(
            columns=["file", "audio"], batch_size=6, use_threads=False
        ):
            for row in batch.to_pylist():
                n = Path(row["file"]).stem + ".wav"
                if n in mapping:
                    c = mapping.pop(n)
                    blob = row["audio"]["bytes"]
                    Path(c["path"]).write_bytes(blob)
                    c["sha256"] = hashlib.sha256(blob).hexdigest()
    assert not mapping
    dst = OUT / "fresh.json"
    doc = json.dumps(result, indent=2) + "\n"
    if dst.exists():
        assert dst.read_text() == doc
    else:
        dst.write_text(doc)
    print({k: {s: len(v) for s, v in block.items()} for k, block in result.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--local-tsv", type=Path)
    prepare(p.parse_args().local_tsv)
