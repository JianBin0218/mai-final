"""Fetch the pinned MiDashengLM snapshot and verify every downloaded file."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cross_model"))
from fetch_phi import snapshot

REV = "f7b0fdb745fc7997a62443007191b50f1c94702b"
BASE = "https://huggingface.co/mispeech/midashenglm-7b-1021-bf16"

if __name__ == "__main__":
    snapshot(
        BASE,
        REV,
        ROOT / "cache/dasheng",
        (".json", ".py", ".txt", ".jinja", ".safetensors"),
    )
