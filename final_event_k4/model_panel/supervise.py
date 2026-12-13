"""Continue a serialized panel run after the originating chat process exits."""

import hashlib
import json
import os
from pathlib import Path
import selectors
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path("final_event_k4")
PANEL = ROOT / "model_panel"
STATUS = ROOT / "tmp/panel_supervisor.json"


def record(status, **fields):
    tmp = STATUS.with_suffix(".part")
    tmp.write_text(
        json.dumps(
            dict(
                status=status,
                gpu_dispatch_file="panel_gpu_dispatch.json",
                updated=datetime.now(timezone.utc).isoformat(),
                pid=os.getpid(),
                **fields,
            ),
            indent=2,
        )
        + "\n"
    )
    tmp.replace(STATUS)


def await_exit(pids):
    with selectors.DefaultSelector() as events:
        for pid in set(pids):
            try:
                fd = os.pidfd_open(pid)
            except ProcessLookupError:
                continue
            events.register(fd, selectors.EVENT_READ)
        while events.get_map():
            for item, _ in events.select():
                events.unregister(item.fd)
                os.close(item.fd)


def main():
    gpu, *pids = sys.argv[1:]
    record("supervising existing panel processes", observed_pids=pids)
    await_exit(map(int, pids))
    record("resuming and verifying archived stages")
    result = subprocess.run(["bash", str(PANEL / "run_panel.sh"), gpu])
    if result.returncode:
        record("stage requires attention", exit_code=result.returncode)
        return result.returncode
    names = [
        "scorecard.csv",
        "axis_comparison.csv",
        "comparison.csv",
        "gates.csv",
        "median_calibration.csv",
        "results.json",
    ]
    hashes = {n: hashlib.sha256((PANEL / n).read_bytes()).hexdigest() for n in names}
    record("complete", hashes=hashes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
