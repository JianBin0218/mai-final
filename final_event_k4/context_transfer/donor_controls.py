"""Identify swaps matched on the presence of all other annotated event classes."""
from hashlib import sha1
import json
from pathlib import Path

import numpy as np


def matched_windows(directory, clips):
    sources = json.loads((directory / "sources.json").read_text())["parents"]
    frames = {}
    for source in sources:
        name = source["parent"]
        path = directory.parent / "cache/context_transfer/labels" / (name + ".csv")
        data = path.read_bytes()
        assert sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() == source["annotation_git"]
        frames[name] = np.loadtxt(path, delimiter=",", dtype=float, ndmin=2)[:, :2].astype(int)
    flags = {}
    for clip in clips:
        rows = frames[clip["parent"]]
        start = clip["start"] * 10
        window = rows[(rows[:, 0] >= start) & (rows[:, 0] < start + 60)]
        flags[clip["id"]] = set(window[:, 1])
    matched = set()
    for clip in clips:
        cid, donor = clip["id"], clip["donor"]
        differences = flags[cid] ^ flags[donor]
        event = clip["classes"][1]
        assert event in differences
        if differences == {event}:
            matched.add(cid)
    return matched

