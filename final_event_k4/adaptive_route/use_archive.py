"""Export a scored 24 KiB record, or answer new questions using its frozen router."""

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

from routing import Router, unpack
from tasks import OUT, ROOT


def export(name, seed, cid, dest):
    folder = OUT / name
    hdr = folder / "headers.csv"
    audit = json.loads((folder / "audit.json").read_text())
    assert hashlib.sha256(hdr.read_bytes()).hexdigest() == audit["hashes"][str(hdr)]
    with hdr.open() as f:
        header = next(
            r for r in csv.DictReader(f) if r["id"] == cid and int(r["seed"]) == seed
        )
    clips = json.loads((OUT / "manifest.json").read_text())
    source = next(c["writer"] for c in clips if c["id"] == cid)
    blob = (ROOT / "cache/opus_confirm/streams" / (cid + "-split.ogg")).read_bytes()
    packet = bytes.fromhex(header["header"]) + source.encode() + b"\0" + blob
    assert (
        len(packet) <= 24576
        and hashlib.sha256(packet).hexdigest() == header["packet_sha256"]
    )
    with dest.open("xb") as f:
        f.write(packet)


def answer(name, seed, archive, queries, decisions_only=False):
    packet = archive.read_bytes()
    if not 2 < len(packet) <= 24576:
        raise ValueError("Invalid record size")
    margin, source, blob = unpack(packet)
    if bytes(blob[:4]) != b"OggS":
        raise ValueError("Invalid Opus record")
    weights = json.loads((OUT / "weights.json").read_text())
    router = Router(weights, name)
    features = None
    for query in queries:
        branch, proposal, gain = router.decide(source, query, margin, seed)
        result = dict(question=query, candidate=proposal, branch=branch)
        if proposal != "audio":
            result["estimated_accuracy_gain"] = gain
        if branch != "audio":
            result["answer"] = "Yes" if (margin > 0) ^ (branch == "opposite") else "No"
        elif not decisions_only:
            if features is None:
                if (
                    not os.environ.get("CUDA_VISIBLE_DEVICES")
                    or "," in os.environ["CUDA_VISIBLE_DEVICES"]
                ):
                    raise ValueError(
                        "Use the project's single-GPU adaptive_ask launcher for acoustic reads"
                    )
                import pandas
                import torch

                sys.path.insert(0, str((ROOT / "opus_dialog").resolve()))
                from evaluate import old, native

                old.configure()
                with torch.inference_mode():
                    model = old.get_model(name)
                    features = old.get_features(model, name, blob)
            with torch.inference_mode():
                votes = native(model, features, query)
            result["layout_answers"] = ["Yes" if v else "No" for v in votes]
            if votes[0] == votes[1]:
                result["answer"] = result["layout_answers"][0]
        print(json.dumps(result, ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["qwen", "dasheng", "voxtral"])
    sub = p.add_subparsers(dest="op", required=True)
    e = sub.add_parser("export")
    e.add_argument("seed", type=int, choices=[17, 23, 41])
    e.add_argument("clip_id")
    e.add_argument("dest", type=Path)
    a = sub.add_parser("ask")
    a.add_argument("seed", type=int, choices=[17, 23, 41])
    a.add_argument("archive", type=Path)
    a.add_argument("questions", nargs="+")
    a.add_argument("--decisions-only", action="store_true")
    args = p.parse_args()
    if args.op == "export":
        export(args.model, args.seed, args.clip_id, args.dest)
    else:
        answer(args.model, args.seed, args.archive, args.questions, args.decisions_only)


if __name__ == "__main__":
    main()
