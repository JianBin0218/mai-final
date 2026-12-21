"""Restore the pinned backbone and record the resolved local revision for run.py."""

import json
import os
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

REPO = "Qwen/Qwen2-Audio-7B-Instruct"
REV = "0a095220c30b7b31434169c3086508ef3ea5bf0a"
if __name__ == "__main__":
    dst = Path(os.environ.get("MAI_MODEL_DIR", "model"))
    info = HfApi().model_info(REPO, revision=REV)
    assert info.sha == REV
    snapshot_download(
        REPO,
        revision=REV,
        local_dir=dst,
        max_workers=2,
        allow_patterns=["*.safetensors", "*.json", "*.txt"],
    )
    (dst / "manifest.json").write_text(json.dumps(dict(id=REPO, sha=info.sha)) + "\n")
