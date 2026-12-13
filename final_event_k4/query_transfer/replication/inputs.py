"""Check the inputs fixed for replication using only the Python standard library."""

import hashlib
import json
from pathlib import Path

Q = Path("final_event_k4/query_transfer")
R = Q / "replication"


def fingerprints():
    paths = [
        R / "protocol.txt",
        R / "manifest.json",
        R / "sources.json",
        Q / "urban" / "metadata.csv",
        Q / "urban" / "excluded_parents.json",
        Q / "urban" / "sources.json",
    ]
    for s in (17, 23, 41):
        run = Q.parent if s == 17 else Q.parent / f"seed-{s}"
        paths.extend(
            (
                run / "question.pt",
                run / "audio_only.pt",
                Q / "single_clip" / str(s) / "decoder.npz",
            )
        )
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def verify():
    saved = json.loads((R / "inputs.json").read_text())
    assert saved == fingerprints(), (
        "source manifests, protocols or weights differ from the frozen replication inputs"
    )


if __name__ == "__main__":
    verify()
