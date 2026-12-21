"""Allocate the Ogg Opus stream only from the sample count and serialized bytes."""

import csv
import hashlib
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

BASE = Path("final_event_k4")
OUT = BASE / "wave_cache"
STORE = BASE / "split_store"
sys.path.insert(0, str((BASE / "confirm").resolve()))
from stats import digest


def cohort(name):
    manifest = (STORE if name == "fresh" else BASE / "confirm") / "manifest.json"
    folder = STORE if name == "fresh" else STORE / "broad"
    return json.loads(manifest.read_text()), folder


def fit_stream(x, capacity):
    def encode(samples, rate, level):
        stream = io.BytesIO()
        sf.write(
            stream, samples, rate, format="OGG", subtype="OPUS", compression_level=level
        )
        return stream.getvalue()

    for rate, samples in ((16000, x), (8000, resample_poly(x, 1, 2))):
        maximum = encode(samples, rate, 1.0)
        if len(maximum) > capacity:
            continue
        best = encode(samples, rate, 0.0)
        if len(best) <= capacity:
            return best, rate, 0.0
        low, high = 0.0, 1.0
        best = maximum
        for _ in range(7):
            mid = (low + high) / 2
            trial = encode(samples, rate, mid)
            if len(trial) <= capacity:
                high, best = mid, trial
            else:
                low = mid
        return best, rate, high
    raise ValueError("No full-duration stream fit within the allocated bytes")


def decoded_reference(group, name):
    path = OUT / "decoded_sha256.csv"
    if not path.exists():
        return {}
    with path.open() as f:
        return {
            r["id"]: r["sha256"]
            for r in csv.DictReader(f)
            if r["cohort"] == group and r["model"] == name
        }


def validate_blob(data, entry, header, pcm_hashes):
    assert data[:2] == header and len(data) == entry["bytes"] <= entry["budget"]
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        # Ogg assigns a fresh stream serial when reconstructed. Verify the actual
        # decoder input against the original run before accepting an alternate file.
        y, sr = sf.read(io.BytesIO(data[2:]), dtype="float32")
        assert abs(len(y) / sr - entry["samples"] / 16000) <= 1 / 8000
        assert hashlib.sha256(y.tobytes()).hexdigest() == pcm_hashes[entry["id"]]


def main():
    sys.path.insert(0, str(Path.cwd()))
    from baseline import waveform

    for group in ("fresh", "broad"):
        split, root = cohort(group)
        for name in ("dasheng", "qwen"):
            records = torch.load(root / name / "17/records.pt", weights_only=True)
            folder = OUT / group / name
            folder.mkdir(parents=True, exist_ok=True)
            manifest = folder / "streams.json"
            original = json.loads(manifest.read_text()) if manifest.exists() else None
            existing = {r["id"]: r for r in original["items"]} if original else {}
            pcm = decoded_reference(group, name)
            if original:
                assert original["protocol"] == digest(
                    OUT / "protocol.txt"
                ) and original["source"] == digest(root / name / "17/records.pt")
                assert set(existing) == set(records)

            def one(c):
                assert digest(Path(c["path"])) == c["sha256"]
                rec = records[c["id"]]
                header = (
                    rec.flatten()[:1].contiguous().view(torch.uint8).numpy().tobytes()
                )
                assert len(header) == 2
                budget = rec.numel() * rec.element_size()
                path = folder / (c["id"] + ".opusbin")
                if original:
                    entry = existing[c["id"]]
                    if not path.exists():
                        x = waveform(c["path"])
                        samples = (
                            x if entry["rate"] == 16000 else resample_poly(x, 1, 2)
                        )
                        buf = io.BytesIO()
                        sf.write(
                            buf,
                            samples,
                            entry["rate"],
                            format="OGG",
                            subtype="OPUS",
                            compression_level=entry["level"],
                        )
                        restored = header + buf.getvalue()
                        validate_blob(restored, entry, header, pcm)
                        tmp = path.with_suffix(".part")
                        tmp.write_bytes(restored)
                        tmp.replace(path)
                    validate_blob(path.read_bytes(), entry, header, pcm)
                    return entry
                x = waveform(c["path"])
                blob, rate, level = fit_stream(x, budget - len(header))
                y, sr = sf.read(io.BytesIO(blob), dtype="float32")
                assert (
                    abs(len(y) / sr - len(x) / 16000) <= 1 / 8000
                    and np.isfinite(y).all()
                )
                path = folder / (c["id"] + ".opusbin")
                tmp = path.with_suffix(".part")
                tmp.write_bytes(header + blob)
                tmp.replace(path)
                assert path.stat().st_size <= budget
                return dict(
                    id=c["id"],
                    group=c["group"],
                    sha256=digest(path),
                    budget=budget,
                    bytes=path.stat().st_size,
                    level=level,
                    rate=rate,
                    samples=len(x),
                )

            with ThreadPoolExecutor(max_workers=3) as ex:
                rows = list(ex.map(one, split["test"]))
            if original:
                continue
            manifest.write_text(
                json.dumps(
                    dict(
                        protocol=digest(OUT / "protocol.txt"),
                        libsndfile=sf.__libsndfile_version__,
                        soundfile=sf.__version__,
                        source=digest(root / name / "17/records.pt"),
                        items=rows,
                    ),
                    indent=2,
                )
                + "\n"
            )
            print(group, name, len(rows), flush=True)


if __name__ == "__main__":
    main()
