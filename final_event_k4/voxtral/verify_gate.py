"""Recompute the development gate and check the frozen input provenance on CPU."""
import hashlib
import json
import sys
from pathlib import Path

BASE = Path("final_event_k4")
OUT = BASE / "voxtral"
DEV = BASE / "third_model"
sys.path.insert(0, str(DEV.resolve()))
from gate import gate_statistics


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    audit = json.loads((OUT / "audit.json").read_text())
    before = json.loads((OUT / "dev_result.json").read_text())
    assert audit["revision"] == json.loads((OUT / "files.json").read_text())["revision"]
    for key,path in (("files",OUT / "files.json"), ("pairs",DEV / "pairs.json"),
                     ("development_waveforms",DEV / "dev_waveforms.json"), ("result",OUT / "dev_result.json")):
        assert audit[key] == digest(path)
    for path,sha in json.loads((DEV/"dev_waveforms.json").read_text()).items():
        assert digest(BASE/"cache/dev"/path)==sha
    assert len(set(audit["ids"])) == 2
    assert gate_statistics(OUT, DEV / "pairs.json") == before
    print("Voxtral development eligibility:", before["pass"])


if __name__ == "__main__":
    main()
