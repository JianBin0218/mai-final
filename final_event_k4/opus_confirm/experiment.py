"""Write actual records and read in an independent process with synchronized latency."""

import csv
import hashlib
import io
import json
import os
import struct
import sys
import time
from pathlib import Path

import pandas  # Initialize before adding the local bottleneck.py.
import soundfile as sf
import torch

ROOT = Path("final_event_k4")
OUT = ROOT / "opus_confirm"
CACHE = ROOT / "cache/opus_confirm"
SEEDS = (17, 23, 41)
sys.path.insert(0, str((ROOT / "repair").resolve()))
# The filename of this entry point is also experiment.py, so load the repair module
# from the explicitly prepended directory, not as a script-level self import.
from experiment import configure, load_model, run


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def filehash(path):
    return sha(path.read_bytes())


def get_model(name):
    if name == "voxtral":
        sys.path.insert(0, str((ROOT / "model_panel").resolve()))
        from transfer_panel import Writer

        return Writer(name)
    x, _, _ = load_model(name)
    if name == "qwen":
        x.m.cache_dir = None
    return x


def frozen(name, x):
    states = {}
    for s in SEEDS:
        if name == "qwen":
            src = ROOT if s == 17 else ROOT / f"seed-{s}"
        elif name == "dasheng":
            src = ROOT / "third_model" / str(s)
        else:
            src = ROOT / "model_panel/voxtral" / str(s)
        ax = (
            (ROOT / "model_panel/axis" if name == "voxtral" else ROOT / "decision_axis")
            / name
            / str(s)
        )
        audit = json.loads((ax / "audit.json").read_text())
        w = src / "question.pt"
        a = ax / "axis.pt"
        assert filehash(w) == audit["source"] and filehash(a) == audit["axis_sha256"]
        states[s] = (
            torch.load(w, map_location=x.device, weights_only=True),
            torch.load(a, map_location=x.device, weights_only=True),
            audit,
        )
    return states


def write(name, x, clips):
    states = frozen(name, x)
    coords = {}
    for c in clips:
        assert filehash(Path(c["path"])) == c["sha256"]
        first = {}
        for s, (state, axis, _) in states.items():
            x.w.load_state_dict(state)
            z = x.write(c["path"], [c["writer"]])[0]
            value = z.flatten().dot(axis["axis"]) - axis["threshold"]
            assert torch.isfinite(value)
            first[str(s)] = (
                value.to(torch.bfloat16)
                .reshape(1)
                .cpu()
                .view(torch.uint8)
                .numpy()
                .tobytes()
                .hex()
            )
        coords[c["id"]] = first
        if hasattr(x, "prefix"):
            x.prefix.cache_clear()
        x.audio.cache_clear()
    return {
        "coordinates": coords,
        "checkpoints": {s: v[2]["source"] for s, v in states.items()},
        "axes": {s: v[2]["axis_sha256"] for s, v in states.items()},
    }


def pack(name, clips):
    coords = json.loads((OUT / name / "write.json").read_text())
    assert coords["manifest"] == filehash(OUT / "manifest.json") and coords[
        "protocol"
    ] == filehash(OUT / "protocol.txt")
    streams = json.loads((OUT / "streams.json").read_text())
    records = {}
    folder = CACHE / name
    folder.mkdir(exist_ok=True)
    for c in clips:
        cid = c["id"]
        meta = {}
        blob = (CACHE / "streams" / (cid + "-split.ogg")).read_bytes()
        assert sha(blob) == streams[cid]["split"]["sha256"]
        for s in SEEDS:
            data = (
                bytes.fromhex(coords["coordinates"][cid][str(s)])
                + c["writer"].encode()
                + b"\0"
                + blob
            )
            assert len(data) <= 24576
            (folder / f"{cid}-{s}.bin").write_bytes(data)
            meta[s] = sha(data)
        records[cid] = meta
    return {
        "records": records,
        "write": filehash(OUT / name / "write.json"),
        "streams": filehash(OUT / "streams.json"),
    }


def get_features(x, name, data):
    if name != "voxtral":
        return type(x).audio.__wrapped__(x, io.BytesIO(data))
    # The native Voxtral processor expects a path. Use an anonymous RAM file.
    # Decode Opus first so the processor receives the same supported WAV format as the writer.
    pcm, rate = sf.read(io.BytesIO(data), dtype="float32")
    with os.fdopen(os.memfd_create("voxtral-wav"), "w+b") as f:
        sf.write(f, pcm, rate, format="WAV", subtype="FLOAT")
        f.flush()
        f.seek(0)
        return type(x).audio.__wrapped__(x, f"/proc/self/fd/{f.fileno()}")


def answer(x, name, data, split, query, features=None):
    if split:
        end = data.index(b"\0", 2)
        if data[2:end].decode() == query:
            value = struct.unpack("<f", b"\0\0" + data[:2])[0]
            return [int(value > 0)] * 2, None
        data = memoryview(data)[end + 1 :]
    if features is None:
        features = get_features(x, name, data)
    logits = x.read([features, features], [query + run.SUFFIX[layout] for layout in (0, 1)])
    vals = logits.tolist()
    assert all(abs(v) < float("inf") for row in vals for v in row)
    return [
        int((b > a) == bool(layout)) for layout, (a, b) in enumerate(vals)
    ], features


def measured(x, name, data, split, query, gpu, features=None):
    if gpu:
        torch.cuda.synchronize()
    start = time.perf_counter_ns()
    value, f = answer(x, name, data, split, query, features)
    if gpu:
        torch.cuda.synchronize()
    return value, (time.perf_counter_ns() - start) / 1e6, f


def read(name, x, clips):
    meta = json.loads((OUT / name / "pack.json").read_text())
    streams = json.loads((OUT / "streams.json").read_text())
    assert meta["streams"] == filehash(OUT / "streams.json") and meta[
        "write"
    ] == filehash(OUT / name / "write.json")
    assert meta["protocol"] == filehash(OUT / "protocol.txt") and meta[
        "manifest"
    ] == filehash(OUT / "manifest.json")
    # Use non-test synthetic audio to warm the feature and scoring paths.
    import numpy as np

    buf = io.BytesIO()
    sf.write(
        buf,
        np.sin(np.arange(48000) * 0.09).astype("float32") * 0.05,
        16000,
        format="OGG",
        subtype="OPUS",
    )
    for _ in range(3):
        answer(x, name, buf.getvalue(), False, "Can you hear a sound?")
    for q in sorted({c[k] for c in clips for k in ("writer", "followup")}):
        for layout in (0, 1):
            x.template(q + run.SUFFIX[layout])
    rows = []
    # Shuffle with fixed seed so order does not follow quartet or truth.
    import random

    ordered = clips.copy()
    random.Random(20261219).shuffle(ordered)
    for idx, c in enumerate(ordered):
        cid = c["id"]
        first = c["writer"]
        new = c["followup"]
        assert first != new
        pure = (CACHE / "streams" / (cid + "-pure.ogg")).read_bytes()
        assert sha(pure) == streams[cid]["pure"]["sha256"] and len(pure) <= 24576
        archives = {}
        for s in SEEDS:
            data = (CACHE / name / f"{cid}-{s}.bin").read_bytes()
            header = 3 + len(first.encode())
            assert sha(data) == meta["records"][cid][str(s)] and len(data) <= 24576
            assert data[2:header] == first.encode() + b"\0"
            assert sha(data[header:]) == streams[cid]["split"]["sha256"]
            archives[s] = data
        predictions = {}
        times = {}
        for j, query in enumerate((first, new)):
            for split in (False, True) if (idx + j) % 2 == 0 else (True, False):
                archive = archives[17] if split else pure
                pred, ms, _ = measured(
                    x, name, archive, split, query, not (split and j == 0)
                )
                predictions[split, j] = pred
                times[split, j] = ms
        for split in (False, True) if idx % 2 else (True, False):
            archive = archives[17] if split else pure
            p1, m1, feat = measured(x, name, archive, split, first, not split)
            p2, m2, _ = measured(x, name, archive, split, new, True, feat)
            assert p1 == predictions[split, 0] and p2 == predictions[split, 1]
            for j in (0, 1):
                for s in SEEDS:
                    p = (
                        answer(x, name, archives[s], True, first)[0]
                        if split and j == 0
                        else predictions[split, j]
                    )
                    rows.append(
                        {
                            "id": cid,
                            "group": c["group"],
                            "seed": s,
                            "arm": "split" if split else "pure",
                            "question": ("original", "followup")[j],
                            "truth": (c["old"], c["new"])[j],
                            "yes0": p[0],
                            "yes1": p[1],
                            "bytes": len(archive),
                            "cold_ms": times[split, j],
                            "sequence_ms": m1 + m2,
                            "sequence_step_ms": (m1, m2)[j],
                        }
                    )
    p = OUT / name / "scores.csv"
    with p.with_suffix(".part").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    p.with_suffix(".part").replace(p)
    return {
        "scores": filehash(p),
        "pack": filehash(OUT / name / "pack.json"),
        "measured_seed": 17,
        "gpu": torch.cuda.get_device_name(),
        "physical_gpu": os.environ["CUDA_VISIBLE_DEVICES"],
        "rows": len(rows),
    }


@torch.inference_mode()
def main(name, stage):
    assert name in ("qwen", "dasheng", "voxtral") and stage in ("write", "pack", "read")
    configure()
    clips = json.loads((OUT / "manifest.json").read_text())
    dest = OUT / name
    dest.mkdir(exist_ok=True)
    if stage == "pack":
        audit = pack(name, clips)
    else:
        model = get_model(name)
        audit = (
            write(name, model, clips) if stage == "write" else read(name, model, clips)
        )
    audit.update(
        protocol=filehash(OUT / "protocol.txt"),
        manifest=filehash(OUT / "manifest.json"),
    )
    path = dest / (stage + ".json")
    path.with_suffix(".part").write_text(json.dumps(audit, indent=2) + "\n")
    path.with_suffix(".part").replace(path)
    print(name, stage, "complete", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
