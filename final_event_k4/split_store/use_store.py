"""Write one audio record and ask it new questions from a separate process."""

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from codec import decode, pack, read_branch, temporal_means
from router import classify

BASE = Path("final_event_k4")
sys.path.insert(0, str((BASE / "repair").resolve()))
from experiment import configure, load_model, run


@torch.no_grad()
def main(name, argv):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    w = sub.add_parser("write")
    w.add_argument("waveform", type=Path)
    w.add_argument("first_question")
    w.add_argument("archive", type=Path)
    q = sub.add_parser("ask")
    q.add_argument(
        "--semantic",
        action="store_true",
        help="use the experimental text-only relation classifier",
    )
    q.add_argument("archive", type=Path)
    q.add_argument("questions", nargs="+")
    args = p.parse_args(argv)
    configure()
    x, _, writer_sha = load_model(name)
    basis_path = BASE / "split_store" / name / "basis.pt"
    params = torch.load(basis_path, map_location=x.device, weights_only=True)
    metadata = dict(
        model=name, seed=run.SEED, basis=run.sha(basis_path), writer=writer_sha
    )
    if args.action == "write":
        # Raw paths can be reused for changed content outside the locked experiment.
        if name == "qwen":
            x.m.cache_dir = None
        path = str(args.waveform.resolve(strict=True))
        axis_path = BASE / "decision_axis" / name / str(run.SEED) / "axis.pt"
        axis = torch.load(axis_path, map_location=x.device, weights_only=True)
        z = x.write(path, [args.first_question])[0]
        signed = z.flatten().dot(axis["axis"]) - axis["threshold"]
        record = pack(temporal_means(x.audio(path), 64), signed, params).cpu()
        # Exclusive link prevents accidental replacement of an existing recording.
        with NamedTemporaryFile(dir=args.archive.parent, delete=False) as tmp:
            try:
                torch.save(
                    dict(
                        metadata=metadata,
                        first_question=args.first_question,
                        record=record,
                    ),
                    tmp,
                )
                tmp.flush()
                os.link(tmp.name, args.archive)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
        print(
            json.dumps(
                dict(
                    bytes=record.numel() * record.element_size(),
                    record=run.tensor_id(record),
                )
            )
        )
    else:
        obj = torch.load(args.archive, map_location="cpu", weights_only=True)
        if obj["metadata"] != metadata:
            raise ValueError(
                "Select the same model, writer seed and shared basis used when writing."
            )
        record = obj["record"]

        def acoustic(z, query):
            seq = decode(z.to(x.device), params)
            return x.read([seq, seq], [query + run.SUFFIX[o] for o in (0, 1)]).tolist()

        results = []
        for question in args.questions:
            first = obj["first_question"]
            branch = (
                classify(x, first, question, run.SUFFIX)[0]
                if args.semantic
                else ("same" if question == first else "audio")
            )
            a, b = read_branch(record, branch, question, acoustic)
            # Report each option layout; the aggregate prediction averages signed margins.
            margins = [a[0] - a[1], b[1] - b[0]]
            results.append(
                dict(
                    question=question,
                    answer="yes" if sum(margins) > 0 else "no",
                    branch={
                        "same": "original",
                        "audio": "acoustic",
                        "opposite": "inverted",
                    }[branch],
                    yes_margins=margins,
                )
            )
        print(json.dumps(dict(record=run.tensor_id(record), answers=results)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
