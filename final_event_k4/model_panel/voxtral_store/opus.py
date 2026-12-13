"""Byte-matched waveform alternative for the Voxtral follow-up."""

import hashlib
import io
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import soundfile as sf
import torch

BASE = Path("final_event_k4")
OUT = BASE / "model_panel/voxtral_store"
CACHE = BASE / "cache/voxtral_store"
MANIFEST = BASE / "query_transfer/manifest.json"
sys.path.insert(0, str((BASE / "wave_cache").resolve()))
from prepare_codec import fit_stream


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write():
    sys.path.insert(0, str(Path.cwd()))
    from baseline import waveform

    audit = json.loads((OUT / "write.json").read_text())
    wave_hashes = {
        p: h
        for group in json.loads((BASE / "waveform_sha256.json").read_text()).values()
        for p, h in group.items()
    }
    entries = {}
    for p, h in audit["records"].items():
        stem = Path(p).stem
        records = CACHE / (stem + ".pt")
        assert (
            sha(records.read_bytes()) == h
            and sha(Path(p).read_bytes()) == wave_hashes[p]
        )
        codes = torch.load(records, weights_only=True)
        budget = codes[0].numel() * codes.element_size()
        assert budget == 24576
        x = waveform(p)
        blob, sr, level = fit_stream(x, budget - 2)
        prepared = []
        for i, header in enumerate(codes[:, 0, 0]):
            data = header.reshape(1).clone().view(torch.uint8).numpy().tobytes() + blob
            assert len(data) == 2 + len(blob) <= budget
            dest = CACHE / (stem + f"-{i}.opusbin")
            dest.write_bytes(data)
            prepared.append(sha(data))
        entries[p] = {
            "hashes": prepared,
            "samples": len(x),
            "bytes": len(data),
            "rate": sr,
            "level": level,
        }
    (OUT / "opus_write.json").write_text(
        json.dumps(
            {
                "records": entries,
                "source": sha((OUT / "write.json").read_bytes()),
                "protocol": sha((OUT / "opus_protocol.txt").read_bytes()),
            },
            indent=2,
        )
        + "\n"
    )


@torch.inference_mode()
def read(model, suffix):
    streams = json.loads((OUT / "opus_write.json").read_text())
    assert streams["source"] == sha((OUT / "write.json").read_bytes()) and streams[
        "protocol"
    ] == sha((OUT / "opus_protocol.txt").read_bytes())
    manifest = json.loads(MANIFEST.read_text())
    rows = []
    with TemporaryDirectory(dir=BASE / "tmp") as temp:
        for domain in ("ESC", "DESED"):
            for c in manifest[domain]:
                p = c["path"]
                stem = Path(p).stem
                item = streams["records"][p]
                blob = None
                scalar = []
                for i, h in enumerate(item["hashes"]):
                    data = (CACHE / (stem + f"-{i}.opusbin")).read_bytes()
                    assert sha(data) == h and len(data) == item["bytes"] <= 24576
                    scalar.append(
                        float(
                            torch.frombuffer(bytearray(data[:2]), dtype=torch.bfloat16)[
                                0
                            ]
                        )
                    )
                    if blob is None:
                        blob = data[2:]
                    assert data[2:] == blob
                y, sr = sf.read(io.BytesIO(blob), dtype="float32")
                assert (
                    y.ndim == 1
                    and abs(len(y) / sr - item["samples"] / 16000) <= 1 / 8000
                )
                decoded = Path(temp) / (stem + ".wav")
                sf.write(decoded, y, sr, subtype="FLOAT")
                features = model.audio(str(decoded))
                questions = [s + suffix[o] for s in c["stems"] for o in (0, 1)]
                scores = model.read([features] * 4, questions)
                assert torch.isfinite(scores).all()
                for j, (a, b) in enumerate(scores.tolist()):
                    target, layout = divmod(j, 2)
                    for i, seed in enumerate((17, 23, 41)):
                        rows.append(
                            {
                                "domain": domain,
                                "group": c["group"],
                                "path": p,
                                "target": target,
                                "layout": layout,
                                "seed": seed,
                                "positions": len(features),
                                "A": a,
                                "B": b,
                                "scalar": scalar[2 * i + target],
                            }
                        )
    pd.DataFrame(rows).to_csv(OUT / "opus_read.csv", index=False)
    (OUT / "opus_read.json").write_text(
        json.dumps(
            {
                "scores": sha((OUT / "opus_read.csv").read_bytes()),
                "write": sha((OUT / "opus_write.json").read_bytes()),
                "rows": len(rows),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    write()
