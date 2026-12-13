"""Choose one compatible free GPU, sleeping on kernel process-exit notifications."""

import csv
import json
import os
import selectors
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def query(kind, columns):
    data = subprocess.check_output(
        [
            "nvidia-smi",
            f"--query-{kind}=" + ",".join(columns),
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return [
        dict(zip(columns, row, strict=True))
        for row in csv.reader(data.splitlines(), skipinitialspace=True)
    ]


# Closing a CUDA context does not require its host process to terminate.
# pidfd handles prompt wakeups; the timeout also covers changes to the set
# of GPU clients between the separate NVML device and process snapshots.
GPU_RECHECK_SECONDS = 120


def report(state, job, **fields):
    status = Path("final_event_k4/tmp/panel_gpu_dispatch.json")
    tmp = status.with_suffix(".part")
    tmp.write_text(
        json.dumps(
            dict(
                state=state,
                job=job,
                checked_at=datetime.now(timezone.utc).isoformat(),
                selector_pid=os.getpid(),
                **fields,
            ),
            indent=2,
        )
        + "\n"
    )
    tmp.replace(status)


def select_card(preferred, job=None):
    minimum_free = int(os.environ.get("EVENT_SHARED_MIN_FREE_MIB", 0))
    own = os.getuid()
    while True:
        cards = query(
            "gpu",
            [
                "index",
                "uuid",
                "name",
                "compute_cap",
                "memory.total",
                "memory.used",
                "memory.free",
                "utilization.gpu",
            ],
        )
        requested = next(c for c in cards if c["index"] == preferred)
        # Both SM 8.6 and 8.9 support BF16 on this project's pinned CUDA build.
        eligible = [
            c
            for c in cards
            if c["compute_cap"] in {"8.6", "8.9"}
            and int(c["memory.total"]) >= int(requested["memory.total"])
        ]
        assert eligible
        eligible.sort(
            key=lambda c: (
                c["index"] != preferred,
                c["name"] != requested["name"],
                int(c["index"]),
            )
        )
        processes = query("compute-apps", ["gpu_uuid", "pid"])
        ours = []
        occupied = {}
        for proc in processes:
            pid = int(proc["pid"])
            try:
                if Path(f"/proc/{pid}").stat().st_uid == own:
                    ours.append(pid)
            except FileNotFoundError:
                continue
            occupied.setdefault(proc["gpu_uuid"], []).append(pid)
        if not ours:
            for c in eligible:
                if minimum_free and int(c["memory.free"]) >= minimum_free:
                    report(
                        "assigned",
                        job,
                        gpu=int(c["index"]),
                        model=c["name"],
                        free_mib=int(c["memory.free"]),
                        utilization=int(c["utilization.gpu"]),
                        existing_clients=len(occupied.get(c["uuid"], [])),
                    )
                    return c["index"]
                if (
                    not minimum_free
                    and c["uuid"] not in occupied
                    and int(c["memory.used"]) < 100
                    and int(c["utilization.gpu"]) < 5
                ):
                    report("assigned", job, gpu=int(c["index"]), model=c["name"])
                    return c["index"]
        pids = ours or [p for c in eligible for p in occupied.get(c["uuid"], [])]
        report(
            "waiting for sufficient GPU memory"
            if minimum_free
            else "waiting for an idle GPU",
            job,
            eligible=[int(c["index"]) for c in eligible],
            same_user_gpu_processes=len(ours),
            max_event_wait_seconds=GPU_RECHECK_SECONDS,
        )
        if not pids:
            # CUDA teardown may leave one stale utilization sample without a PID.
            time.sleep(2)
            continue
        with selectors.DefaultSelector() as sel:
            handles = []
            try:
                for pid in set(pids):
                    try:
                        fd = os.pidfd_open(pid)
                    except ProcessLookupError:
                        break
                    handles.append(fd)
                    sel.register(fd, selectors.EVENT_READ)
                else:
                    sel.select(timeout=GPU_RECHECK_SECONDS)
            finally:
                for fd in handles:
                    os.close(fd)


if __name__ == "__main__":
    job = sys.argv[2:]
    if not job:
        # A launcher already queued before this update passed only the card.
        parent = (
            Path(f"/proc/{os.getppid()}/cmdline")
            .read_bytes()
            .decode()
            .strip("\0")
            .split("\0")
        )
        if len(parent) >= 7 and parent[1].endswith("/repair/launch.sh"):
            job = [parent[3], parent[6], parent[4]]
    print(select_card(sys.argv[1], job))
