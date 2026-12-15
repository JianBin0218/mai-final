"""Score the frozen 32 development quartets from the existing per-record predictions."""
import gzip
import json
from pathlib import Path
import sys
import numpy as np
K = Path("final_event_k4")
HERE = K / "four_query"
A = K / "reuse"
sys.path.insert(0, str(A.resolve()))
from potential import old, as_independent, behavioral, read, save, sha

METRICS = ("match_pair", "redirect_pair", "redirect", "both_correct", "yes")


def evaluate(m):
    rows = []
    folder = A / m / "positions_dev"
    meta = read(folder / "complete.json")
    for i in range(32):
        earlier = old(m, i)
        f = folder / f"{i:02d}.json.gz"
        assert sha(f) == meta["files"][f.name]
        data = json.loads(gzip.decompress(f.read_bytes()))
        cases = {"Matched": earlier["matched"], "Full": earlier["full"], "Rebind": earlier["late_full"]}
        for name in ("uniform_4", "uniform_time_4", "optimal_time_4"):
            values = np.array([c["arms"][name]["logits"] for c in data["items"]])
            cases[name] = as_independent(values.swapaxes(0, 1))
        row = {}
        for k, val in cases.items():
            result = behavioral(val)
            row[k] = {f: result[f].mean().item() for f in METRICS}
        rows.append(row)
    for k in rows[0]:
        print(m, k, " ".join(f"{100*np.mean([r[k][f] for r in rows]):6.2f}" for f in METRICS))
    return rows


if __name__ == "__main__":
    print("order", METRICS)
    save(HERE / "build/reference.json", {m:evaluate(m) for m in ["qwen","dasheng"]})
