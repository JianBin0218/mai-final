"""Independently replay a published urban quartet member through the installed study."""

import csv
import json
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path("final_event_k4").resolve()))
from run import ROOT, SEED, SUFFIX, Experiment, sha
from single_clip.decoder import score_one
from route_memory import save_memory, answer


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    transfer = ROOT / "query_transfer"
    ref = ROOT if SEED == 17 else ROOT / f"seed-{SEED}"
    x = Experiment()
    file = ref / "question.pt"
    assert (
        sha(file)
        == json.loads((ref / "run.json").read_text())["train"]["question"][
            "checkpoint_sha256"
        ]
    )
    x.w.load_state_dict(torch.load(file, weights_only=True))
    c = json.loads((transfer / "urban" / "manifest.json").read_text())[0]
    assert c["db"] == 0
    assert (
        sha(Path(c["path"]))
        == json.loads((ROOT / "waveform_sha256.json").read_text())["urban"][c["path"]]
    )
    with (transfer / "urban" / f"scores-{SEED}.csv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["path"] == c["path"] and r["arm"] == "targeted"
        ]
    assert len(rows) == 8
    z = list(x.write(c["path"], c["stems"]).unbind())
    prompts = [s + SUFFIX[o] for o in (0, 1) for s in c["stems"]]
    with np.load(
        transfer / "single_clip" / str(SEED) / "decoder.npz", allow_pickle=False
    ) as bank:
        for mode, values in (("matched", z), ("redirect", z[::-1])):
            logits = x.read(values * 2, prompts).cpu().numpy()
            for row in (r for r in rows if r["mode"] == mode):
                t, o = int(row["target"]), int(row["layout"])
                a, b = logits[o * 2 + t]
                assert int((b > a) == bool(o)) == int(row["yes"])
                np.testing.assert_allclose(
                    [a, b], [float(row["A"]), float(row["B"])], atol=0.1, rtol=0
                )
                if mode == "redirect" and row["ridge"]:
                    score = score_one(
                        bank, "ridge", c["stems"][t], values[t].cpu().numpy()
                    )
                    np.testing.assert_allclose(
                        score, float(row["ridge"]), atol=0.002, rtol=0
                    )
        with TemporaryDirectory(dir=ROOT / "tmp") as tmp:
            saved = Path(tmp) / "memory.npz"
            writer = c["stems"][1]
            new = c["stems"][0]
            save_memory(saved, z[1].cpu().numpy(), writer, SEED, sha(file))
            with np.load(saved, allow_pickle=False) as memory:
                routed = answer(memory, [writer, new], bank, 0, x)
            native = next(
                r
                for r in rows
                if r["mode"] == "matched" and r["layout"] == "0" and r["target"] == "1"
            )
            other = next(
                r
                for r in rows
                if r["mode"] == "redirect" and r["layout"] == "0" and r["target"] == "0"
            )
            assert [r["answer"] for r in routed] == [
                "yes" if int(native["yes"]) else "no",
                "yes" if float(other["ridge"]) > 0 else "no",
            ]
    print(
        f"Verified checkpoint, waveform, eight choices and the single-recording readout for {c['path']}."
    )


if __name__ == "__main__":
    main()
