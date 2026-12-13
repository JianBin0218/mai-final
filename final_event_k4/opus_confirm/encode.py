"""Create shared Opus streams using only the recording and the byte allowance."""

import hashlib
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas  # Initialize before adding the local bottleneck.py to the import path.
import soundfile as sf

ROOT = Path("final_event_k4")
OUT = ROOT / "opus_confirm"
CACHE = ROOT / "cache/opus_confirm"
sys.path.insert(0, str((ROOT / "wave_cache").resolve()))
from prepare_codec import fit_stream

sys.path.insert(0, str(Path.cwd()))
from baseline import waveform


def encode(c):
    p = Path(c["path"])
    assert hashlib.sha256(p.read_bytes()).hexdigest() == c["sha256"]
    x = waveform(str(p))
    first = c["writer"].encode()
    assert b"\0" not in first
    limit = 24576 - 3 - len(first)
    pure, _, _ = fit_stream(x, 24576)
    split = pure if len(pure) <= limit else fit_stream(x, limit)[0]
    entry = {}
    for arm, blob, cap in [("pure", pure, 24576), ("split", split, limit)]:
        path = CACHE / "streams" / (c["id"] + "-" + arm + ".ogg")
        data, sr = sf.read(io.BytesIO(blob), dtype="float32")
        assert (
            data.ndim == 1
            and abs(len(data) / sr - len(x) / 16000) <= 1 / 8000
            and len(blob) <= cap
        )
        path.write_bytes(blob)
        entry[arm] = {
            "bytes": len(blob),
            "sha256": hashlib.sha256(blob).hexdigest(),
            "pcm": hashlib.sha256(data.tobytes()).hexdigest(),
        }
    return c["id"], entry


if __name__ == "__main__":
    (CACHE / "streams").mkdir(exist_ok=True)
    clips = json.loads((OUT / "manifest.json").read_text())
    with ThreadPoolExecutor(max_workers=3) as pool:
        entries = dict(pool.map(encode, clips))
    (OUT / "streams.json").write_text(json.dumps(entries, indent=2) + "\n")
