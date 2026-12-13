"""Analyze each complete probability stratum on atomic checkpoint publication."""
from contextlib import ExitStack
import ctypes
import os
import select
import sys

from intake import CACHE, OUT
from random_outcomes import analyze
from trace_cost import digest, read


def main(producer):
    root = CACHE.parent / "scores" / digest(OUT / "frozen.json")
    required = {s["key"] + ".json" for s in read(OUT / "sample.json")["samples"]
                if s["split"] == "test" and s["stratum"] == "probability"}
    assert len(required) == 144
    libc = ctypes.CDLL(None, use_errno=True)
    pending = {"voxtral", "qwen", "dasheng"}
    watched = set()
    with ExitStack() as stack:
        fd = libc.inotify_init1(os.O_CLOEXEC)
        if fd < 0:
            raise OSError(ctypes.get_errno(), "inotify_init1")
        stack.callback(os.close, fd)
        def watch(path, mask):
            if path not in watched:
                if libc.inotify_add_watch(fd, os.fsencode(path), mask) < 0:
                    raise OSError(ctypes.get_errno(), f"watch {path}")
                watched.add(path)
        producer_fd = os.pidfd_open(producer)
        stack.callback(os.close, producer_fd)
        watch(root, 0x100)  # IN_CREATE for the model directory
        poll = select.poll()
        poll.register(fd, select.POLLIN)
        poll.register(producer_fd, select.POLLIN)
        stopped = False
        while pending:
            for model in sorted(pending):
                directory = root / model
                if not directory.is_dir():
                    continue
                watch(directory, 0x80)  # IN_MOVED_TO for completed case files
                if required.issubset(os.listdir(directory)):
                    analyze(model)
                    pending.remove(model)
            if pending:
                if stopped:
                    raise RuntimeError(f"Producer exited with incomplete probability strata: {sorted(pending)}")
                events = dict(poll.poll())
                if fd in events:
                    os.read(fd, 65536)
                stopped = producer_fd in events


if __name__ == "__main__":
    main(int(sys.argv[1]))
