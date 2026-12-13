"""Record card-wide load outside the timed queries while the study runner is alive."""

import csv
import json
import os
from pathlib import Path
import selectors
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path("final_event_k4")
out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "opus_confirm/gpu_load.csv"
with selectors.DefaultSelector() as events, out.open("a", newline="", buffering=1) as f:
    fd = os.pidfd_open(int(sys.argv[1]))
    events.register(fd, selectors.EVENT_READ)
    rows = csv.writer(f)
    if f.tell() == 0:
        rows.writerow(
            [
                "utc",
                "model",
                "stage",
                "physical_gpu",
                "utilization_pct",
                "used_mib",
                "initial_other_clients",
            ]
        )
    while True:
        dispatch = json.loads((ROOT / "tmp/panel_gpu_dispatch.json").read_text())
        if dispatch["state"] == "assigned" and dispatch.get("job"):
            gpu = str(dispatch["gpu"])
            data = subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    gpu,
                    "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            )
            util, memory = data.strip().split(", ")
            rows.writerow(
                [
                    datetime.now(timezone.utc).isoformat(),
                    *dispatch["job"][:2],
                    gpu,
                    util,
                    memory,
                    dispatch.get("existing_clients", ""),
                ]
            )
        if events.select(timeout=5):
            break
    os.close(fd)
