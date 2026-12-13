"""Strengthen the explicit-cache baseline using already saved native writer logits."""

import json

import numpy as np
import pandas as pd
import torch

from report_store import OUT, SEEDS, ci, clips, verify_write


def main():
    result = {}
    labels = pd.DataFrame(clips("test")).set_index("id")[["group", "old"]]
    for name in ("qwen", "dasheng"):
        folder = OUT / name
        if not json.loads((folder / "gate.json").read_text())["passed"]:
            continue
        parts = []
        for seed in SEEDS:
            verify_write(name, seed)
            dest = folder / str(seed)
            raw = pd.read_csv(dest / "baselines.csv", dtype={"id": str})
            writer = raw[(raw.question == "matched") & (raw.arm == "writer")].copy()
            writer["margin"] = (writer.A - writer.B) * np.where(
                writer.layout == 0, 1, -1
            )
            margins = writer.groupby("id").margin.mean()
            records = torch.load(dest / "records.pt", weights_only=True)
            rows = []
            for cid, v in labels.iterrows():
                before = records[cid]
                after = before.clone()
                after[0, 0] = margins.at[cid]
                assert torch.equal(before.flatten()[1:], after.flatten()[1:])
                match = lambda z: float(bool(z[0, 0] > 0) == v.old)
                rows.append(
                    dict(
                        seed=seed,
                        group=v.group,
                        native_cache=match(after),
                        axis=match(before),
                        difference=match(before) - match(after),
                    )
                )
            parts.append(pd.DataFrame(rows).groupby(["seed", "group"]).mean())
        result[name] = ci(pd.concat(parts))
    (OUT / "writer_cache_control.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
