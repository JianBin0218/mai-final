"""Write once, then read one or more trained event questions from a four-vector memory."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
from single_clip.decoder import score_one

ROOT = Path("final_event_k4")
Q = ROOT / "query_transfer"


def save_memory(path, latent, question, seed, checkpoint):
    # Link a complete archive into place. An existing memory is never overwritten.
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            np.savez(
                tmp,
                latent=latent,
                question=np.array(question),
                seed=np.array(seed),
                checkpoint=np.array(checkpoint),
            )
            tmp.flush()
            os.link(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def gpu_model(seed, load_writer=False):
    import torch

    sys.path.insert(0, str(ROOT.resolve()))
    from run import Experiment, sha

    ref = ROOT if seed == 17 else ROOT / f"seed-{seed}"
    expected = json.loads((ref / "run.json").read_text())["train"]["question"][
        "checkpoint_sha256"
    ]
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    model = Experiment()
    if load_writer:
        file = ref / "question.pt"
        assert sha(file) == expected
        model.w.load_state_dict(torch.load(file, weights_only=True))
    return model, expected


def answer(memory, readers, bank, layout, model=None):
    z = memory["latent"]
    writer = str(memory["question"])
    if z.shape != (4, 4096) or not np.isfinite(z).all():
        raise ValueError("invalid four-vector memory")
    if str(bank["checkpoint"]) != str(memory["checkpoint"]) or int(bank["seed"]) != int(
        memory["seed"]
    ):
        raise ValueError("decoder bank and writer checkpoint differ")
    answers = []
    for q in readers:
        if q != writer and q not in bank["labels"]:
            raise ValueError(f"no trained decoder for {q}")
        if q == writer:
            import torch
            from run import SUFFIX

            with torch.no_grad():
                a, b = model.read(
                    [torch.as_tensor(z, device=model.device)], [q + SUFFIX[layout]]
                )[0].tolist()
            yes = (b > a) == bool(layout)
            branch = "native"
        else:
            yes = score_one(bank, "ridge", q, z) > 0
            branch = "ridge"
        answers.append(dict(question=q, answer="yes" if yes else "no", readout=branch))
    return answers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    write = sub.add_parser("write")
    write.add_argument("audio", type=Path)
    write.add_argument("writer_question")
    write.add_argument("memory", type=Path)
    read = sub.add_parser("ask")
    read.add_argument("memory", type=Path)
    read.add_argument("readers", nargs="+")
    read.add_argument("--layout", choices=(0, 1), type=int, default=0)
    args = parser.parse_args()
    if args.action == "write":
        import torch

        seed = int(os.environ.get("EVENT_WRITER_SEED", "17"))
        model, checkpoint = gpu_model(seed, True)
        # User-supplied audio paths can be reused for new content.
        model.m.cache_dir = None
        with torch.no_grad():
            z = model.write(str(args.audio), [args.writer_question])[0].cpu().numpy()
        save_memory(args.memory, z, args.writer_question, seed, checkpoint)
    else:
        with np.load(args.memory, allow_pickle=False) as m:
            seed = int(m["seed"])
            model = None
            if str(m["question"]) in args.readers:
                model, checkpoint = gpu_model(seed)
                if checkpoint != str(m["checkpoint"]):
                    raise ValueError("saved memory and current writer record differ")
            with np.load(
                Q / "single_clip" / str(seed) / "decoder.npz", allow_pickle=False
            ) as bank:
                print(
                    json.dumps(
                        answer(m, args.readers, bank, args.layout, model), indent=2
                    )
                )


if __name__ == "__main__":
    main()
