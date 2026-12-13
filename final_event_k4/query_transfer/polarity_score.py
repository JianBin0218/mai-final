"""Read a frozen same-event memory with true logical complements of the same template."""

import csv
import json
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path("final_event_k4").resolve()))
from run import ROOT, SEED, Experiment, SUFFIX, sha

XFER = ROOT / "query_transfer"


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    ref = ROOT if SEED == 17 else ROOT / f"seed-{SEED}"
    run = json.loads((ref / "run.json").read_text())
    domains = json.loads((XFER / "manifest.json").read_text())
    domains["Urban"] = [
        row
        for row in json.loads((XFER / "urban" / "manifest.json").read_text())
        if row["db"] == 0
    ]
    x = Experiment()
    rows = []
    for arm in ("question", "audio_only", "full", "text"):
        if arm in ("full", "text") and SEED != 17:
            continue
        if arm in ("question", "audio_only"):
            checkpoint = ref / f"{arm}.pt"
            assert sha(checkpoint) == run["train"][arm]["checkpoint_sha256"]
            x.w.load_state_dict(torch.load(checkpoint, weights_only=True))
        for domain, items in domains.items():
            for c in items:
                stems = c["stems"]
                phrases = [
                    s.removeprefix("Can you hear ").removesuffix("?") for s in stems
                ]
                assert ["Can you hear " + p + "?" for p in phrases] == stems
                if arm == "question":
                    memories = list(x.write(c["path"], stems).unbind())
                elif arm == "audio_only":
                    memories = [x.write(c["path"], [None])[0]] * 2
                elif arm == "full":
                    memories = [x.audio(c["path"])] * 2
                else:
                    memories = [None] * 2
                for kind in ("present", "absent"):
                    prompts = [
                        f"Is the following sound {kind} in this recording: {p}?"
                        + SUFFIX[o]
                        for o in (0, 1)
                        for p in phrases
                    ]
                    logits = x.read(memories * 2, prompts)
                    assert torch.isfinite(logits).all()
                    for j, (a, b) in enumerate(logits.tolist()):
                        t, o = j % 2, j // 2
                        rows.append(
                            dict(
                                seed=SEED,
                                arm=arm,
                                domain=domain,
                                group=c["group"],
                                path=c["path"],
                                target=t,
                                event=c["names"][t],
                                presence=c["bits"][t],
                                layout=o,
                                word=kind,
                                yes=int((b > a) == bool(o)),
                                A=a,
                                B=b,
                            )
                        )
            print(arm, domain, len(items), flush=True)
    dst = XFER / "polarity" / f"scores-{SEED}.csv"
    with dst.with_suffix(".part").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    dst.with_suffix(".part").replace(dst)


if __name__ == "__main__":
    main()
