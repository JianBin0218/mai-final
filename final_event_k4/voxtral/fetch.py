from pathlib import Path
import sys

BASE = Path("final_event_k4")
sys.path.insert(0, str((BASE / "cross_model").resolve()))
from fetch_phi import snapshot

REV = "3060fe34b35ba5d44202ce9ff3c097642914f8f3"
if __name__ == "__main__":
    snapshot(
        "https://huggingface.co/mistralai/Voxtral-Mini-3B-2507",
        REV,
        BASE / "cache/voxtral",
        (".json", "-of-00002.safetensors"),
    )
