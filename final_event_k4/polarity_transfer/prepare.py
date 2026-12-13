import ast
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import linear_sum_assignment
from forms import CACHE, NOUN, OUT, ROOT

sys.path.insert(0, str((ROOT / "opus_confirm").resolve()))
from encode import encode

HIST = Path("/tmp2/b12902071/m_final/acoustic_memory_1202")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_id(stem):
    return stem.rsplit("_", 2)[0]


def assign(clips):
    # Allocate equal numbers of positives across topics where possible.
    labs = sorted(NOUN)
    available = {l: sum(l in c["labels"] for c in clips) // 2 for l in labs}
    pos = {l: 0 for l in labs}
    for _ in range(len(clips) // 2):
        possible = [l for l in labs if pos[l] < available[l]]
        if not possible:
            break
        pos[min(possible, key=pos.get)] += 1
    neg = {l: 0 for l in labs}
    for _ in range(len(clips) - sum(pos.values())):
        neg[min(labs, key=lambda l: pos[l] + neg[l])] += 1
    slots = [
        (l, b)
        for l in labs
        for b, num in [(True, pos[l]), (False, neg[l])]
        for _ in range(num)
    ]
    cost = np.random.default_rng(20261222).random((len(clips), len(slots)))
    eligible = np.array([[(l in c["labels"]) == b for l, b in slots] for c in clips])
    cost[~eligible] = 10000
    i, j = linear_sum_assignment(cost)
    assert eligible[i, j].all(), "infeasible source assignment"
    for k, s in zip(i, j):
        clips[k]["wlabel"] = slots[s][0]


def main():
    existing = OUT / "streams.json"
    if existing.exists():
        clips = json.loads((OUT / "manifest.json").read_text())
        streams = json.loads(existing.read_text())
        assert {c["id"] for c in clips} == set(streams)
        for c in clips:
            assert sha(Path(c["path"])) == c["sha256"]
            for tag, meta in streams[c["id"]].items():
                stream = (
                    ROOT / "cache/opus_confirm/streams" / (c["id"] + "-" + tag + ".ogg")
                )
                assert sha(stream) == meta["sha256"]
        print("existing recordings and streams verified", len(clips), flush=True)
        return
    prov = json.loads((ROOT / "query_transfer/provenance.json").read_text())
    old = json.loads((ROOT / "query_transfer/manifest.json").read_text())["DESED"]
    stems = {l: q for c in old for l, q in zip(c["names"], c["stems"]) if l in NOUN}
    blocked = set(
        json.loads((ROOT / "query_transfer/excluded_videos.json").read_text())
    )
    blocked.update(source_id(Path(c["path"]).stem) for c in old)
    for sub in ("public", "desed"):
        for p in (HIST / sub / "clips").glob("*.wav"):
            v = source_id(p.stem)
            blocked.add(v[1:] if len(v) == 12 and v.startswith("Y") else v)
    tsv = HIST / "public/public.tsv"
    assert sha(tsv) == prov["strong_labels"]["sha256"]
    official = defaultdict(set)
    with tsv.open() as src:
        for r in csv.DictReader(src, delimiter="\t"):
            official[Path(r["filename"]).stem].add(r["event_label"])
    files = {}
    for name, h in prov["recordings"]["files"].items():
        p = ROOT / "cache/desed" / name
        assert sha(p) == h
        for batch in pq.ParquetFile(p).iter_batches(
            batch_size=100, columns=["file", "label"], use_threads=False
        ):
            for row in batch.to_pylist():
                cid = Path(row["file"]).stem
                labels = {v["event_label"] for v in ast.literal_eval(row["label"])}
                assert labels == official[cid]
                vid = source_id(cid)
                if vid not in blocked and (vid not in files or cid < files[vid]["id"]):
                    files[vid] = dict(id=cid, video=vid, labels=sorted(labels))
    clips = [files[k] for k in sorted(files)]
    assign(clips)
    selected = {c["id"]: c for c in clips}
    audio = CACHE / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    for name in prov["recordings"]["files"]:
        for batch in pq.ParquetFile(ROOT / "cache/desed" / name).iter_batches(
            batch_size=4, columns=["file", "audio"], use_threads=False
        ):
            for row in batch.to_pylist():
                cid = Path(row["file"]).stem
                if cid in selected:
                    p = audio / (cid + ".wav")
                    p.write_bytes(row["audio"]["bytes"])
                    selected[cid].update(path=str(p), sha256=sha(p))
    assert len({c["sha256"] for c in clips}) == len(clips)
    assert not {c["sha256"] for c in clips} & set(prov["recording_hashes"].values())
    for i, c in enumerate(clips):
        c.update(index=i, writer=stems[c["wlabel"]])

    def save(name, obj):
        p = OUT / name
        body = json.dumps(obj, indent=2) + "\n"
        if p.exists():
            assert p.read_text() == body
        else:
            p.write_text(body)

    save("manifest.json", clips)
    save("stems.json", stems)
    save(
        "sources.json",
        dict(
            excluded_videos=sorted(blocked),
            protocol=sha(OUT / "protocol.txt"),
            forms=sha(OUT / "forms.py"),
            manifest=sha(OUT / "manifest.json"),
            shards=prov["recordings"]["files"],
            labels=sha(tsv),
        ),
    )
    print("frozen sources", len(clips), flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        streams = dict(pool.map(encode, clips))
    p = OUT / "streams.json"
    tmp = p.with_suffix(".part")
    tmp.write_text(json.dumps(streams, indent=2) + "\n")
    tmp.replace(p)


if __name__ == "__main__":
    main()
