"""Re-run the published allocation, keeping identical PCM and accounting for both byte caps."""

import hashlib
import io
import json
import random
import sys
import time
from pathlib import Path

import pandas  # Import before the repository-local bottleneck module.
import soundfile as sf

ROOT = Path("final_event_k4")
BASE = ROOT / "opus_confirm"
OUT = ROOT / "opus_dialog"
sys.path.insert(0, str((ROOT / "wave_cache").resolve()))
from prepare_codec import fit_stream

sys.path.insert(0, str(Path.cwd()))
from baseline import waveform


def main():
    streams = json.loads((BASE / "streams.json").read_text())
    clips = json.loads((BASE / "manifest.json").read_text())
    random.Random(20261220).shuffle(clips)
    rows = []
    for c in clips:
        raw = Path(c["path"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == c["sha256"]
        start = time.perf_counter_ns()
        x = waveform(io.BytesIO(raw))
        pure = fit_stream(x, 24576)[0]
        mid = time.perf_counter_ns()
        limit = 24576 - 3 - len(c["writer"].encode())
        split = pure if len(pure) <= limit else fit_stream(x, limit)[0]
        end = time.perf_counter_ns()
        for arm, blob in [("pure", pure), ("split", split)]:
            pcm, _ = sf.read(io.BytesIO(blob), dtype="float32")
            ref = streams[c["id"]][arm]
            assert (
                len(blob) == ref["bytes"]
                and hashlib.sha256(pcm.tobytes()).hexdigest() == ref["pcm"]
            )
        rows.append(
            dict(id=c["id"], pure_ms=(mid - start) / 1e6, split_ms=(end - start) / 1e6)
        )
    p = OUT / "codec.csv"
    pandas.DataFrame(rows).to_csv(p.with_suffix(".part"), index=False)
    p.with_suffix(".part").replace(p)


if __name__ == "__main__":
    main()
