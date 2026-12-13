"""Reuse the frozen quartet selector, excluding all previous FSD uploaders and clips."""
import json
import sys
from pathlib import Path

BASE = Path("final_event_k4")
sys.path.insert(0, str((BASE / "confirm").resolve()))
from prepare import main

if __name__ == "__main__":
    prior = json.loads((BASE / "confirm/manifest.json").read_text())
    main(BASE / "read_length", 20261212, prior["dev"] + prior["test"])
