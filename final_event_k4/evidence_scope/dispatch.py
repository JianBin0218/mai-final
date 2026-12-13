"""Run an immutable, hash-verified snapshot of the workstation's single-card admission script."""
import hashlib
import json
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    config=json.loads(Path(__file__).with_name("dispatch.json").read_text())
    script=Path(config["path"])
    assert hashlib.sha256(script.read_bytes()).hexdigest()==config["sha256"]
    os.execvp("bash",["bash",str(script),*sys.argv[1:]])
