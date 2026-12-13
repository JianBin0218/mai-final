"""Sleep on filesystem events until all pinned files have been verified and renamed."""

import ctypes
import json
import os
from pathlib import Path
import sys

ROOT = Path("final_event_k4")
libc = ctypes.CDLL(None, use_errno=True)
fd = libc.inotify_init1(os.O_CLOEXEC)
if fd < 0:
    raise OSError(ctypes.get_errno(), "inotify_init1")
for name in sys.argv[1:]:
    cache = ROOT / "cache/panel" / name
    manifest = ROOT / "model_panel" / name / "files.json"
    for directory in (cache, manifest.parent):
        directory.mkdir(parents=True, exist_ok=True)
        if libc.inotify_add_watch(fd, os.fsencode(directory), 0x80 | 0x8 | 0x100) < 0:
            raise OSError(ctypes.get_errno(), str(directory))
    while True:
        if manifest.is_file() and manifest.stat().st_size:
            files = json.loads(manifest.read_text())["files"]
            for parent in {str((cache / f["rfilename"]).parent) for f in files}:
                Path(parent).mkdir(parents=True, exist_ok=True)
                if (
                    libc.inotify_add_watch(fd, os.fsencode(parent), 0x80 | 0x8 | 0x100)
                    < 0
                ):
                    raise OSError(ctypes.get_errno(), parent)
            if all(
                (cache / f["rfilename"]).is_file()
                and (cache / f["rfilename"]).stat().st_size == f["size"]
                for f in files
            ):
                break
        os.read(fd, 65536)
