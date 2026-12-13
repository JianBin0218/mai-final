import json
import sys
from pathlib import Path

BASE = Path("final_event_k4")
sys.path.insert(0, str((BASE / "confirm").resolve()))
from prepare import main

if __name__ == "__main__":
    previous = []
    for study in ("confirm", "read_length"):
        split = json.loads((BASE / study / "manifest.json").read_text())
        previous.extend(split["dev"] + split["test"])
    main(BASE / "split_store", 20261213, previous)
