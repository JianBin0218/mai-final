"""Rebuild the byte-identical development recordings from pinned ESC-50 parents."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path("final_event_k4").resolve()))
from restore_audio import digest, get

ROOT = Path("final_event_k4")
OUT = ROOT / "third_model"


def reconstruct(local_sources):
    cache = ROOT / "cache/dev"
    base = json.loads((ROOT / "audit.json").read_text())["revision"]
    groups = json.loads((OUT / "groups.json").read_text())
    hashes = json.loads((OUT / "dev_waveforms.json").read_text())
    ids = {r["src_file"] for group in groups for r in group}
    main = json.loads((ROOT / "groups.json").read_text())
    assert len(groups) == 32 and len(ids) == 96
    assert ids.isdisjoint(
        r["src_file"] for groups_ in main.values() for group in groups_ for r in group
    )
    clips = cache / "final_pair_pilot/clips"
    clips.mkdir(parents=True, exist_ok=True)
    for i, group in enumerate(groups):
        sources = []
        for row in group:
            name = row["filename"]
            path = cache / "sources" / name
            get(path, f"{base}/audio/{name}", row["sha256"], local_sources)
            wave, sr = sf.read(path, dtype="float32")
            assert sr == 44100 and len(wave) == 220500
            sources.append(wave * (0.9 / np.abs(wave).max()))
        anchor, *events = sources
        for tag, event in zip("yz", events):
            for first in (0, 1):
                a, b = (anchor, event) if first else (event, anchor)
                p = clips / f"g{i:02}-{tag}-{first}.wav"
                sf.write(
                    p,
                    np.concatenate([a, np.zeros(11025, np.float32), b]),
                    sr,
                    subtype="PCM_16",
                )
                assert digest(p) == hashes.pop(str(p.relative_to(cache)))
    assert not hashes
    print(
        f"Verified 96 disjoint ESC sources and reconstructed 128 development WAVs in {cache}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-sources", type=Path)
    reconstruct(parser.parse_args().local_sources)
