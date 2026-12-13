"""Transfer the unmodified split record to Voxtral on the existing panel cohorts."""

import csv
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from transfer_panel import PANEL, ROOT, Writer, run

sys.path.insert(0, str((ROOT / "split_store").resolve()))
from codec import decode, fit_basis, pack, temporal_means

OUT = PANEL / "voxtral_store"
CACHE = ROOT / "cache/voxtral_store"
SEEDS = (17, 23, 41)
MANIFEST = ROOT / "query_transfer/manifest.json"


def coordinates():
    result = {}
    for seed in SEEDS:
        folder = PANEL / "axis/voxtral" / str(seed)
        audit = json.loads((folder / "audit.json").read_text())
        assert run.sha(folder / "scores.csv") == audit["scores"]
        assert run.sha(PANEL / "voxtral" / str(seed) / "question.pt") == audit["source"]
        data = pd.read_csv(folder / "scores.csv")
        old = data.query("arm == 'original' and question == 'matched' and layout == 0")
        values = old.set_index(["path", "writer"], verify_integrity=True).coordinate
        assert len(values) == 512
        result[seed] = values
    return result


def filenames(c):
    return CACHE / (Path(c["path"]).stem + ".pt")


def write(model, clips):
    CACHE.mkdir(parents=True, exist_ok=True)
    train = json.loads((ROOT / "clips.json").read_text())["train"]
    hashes = {
        p: h
        for group in json.loads((ROOT / "waveform_sha256.json").read_text()).values()
        for p, h in group.items()
    }
    assert len({hashes[c["path"]] for c in train}) == 192
    assert not {hashes[c["path"]] for c in train} & {hashes[c["path"]] for c in clips}
    assert all(run.sha(Path(c["path"])) == hashes[c["path"]] for c in train + clips)
    params = fit_basis(model.audio(c["path"]) for c in train)
    basis = CACHE / "basis.pt"
    run.save({k: v.cpu() for k, v in params.items()}, basis)
    coords = coordinates()
    record_hashes = {}
    for c in clips:
        means = temporal_means(model.audio(c["path"]), 64)
        records = torch.stack(
            [
                pack(means, coords[s][c["path"], w], params).cpu()
                for s in SEEDS
                for w in (0, 1)
            ]
        )
        assert torch.equal(
            records.flatten(1)[:, 1:], records.flatten(1)[:1, 1:].expand(6, -1)
        )
        dest = filenames(c)
        run.save(records, dest)
        record_hashes[c["path"]] = run.sha(dest)
    return {
        "basis": run.sha(basis),
        "records": record_hashes,
        "rank": params["basis"].shape[1],
        "width": params["basis"].shape[0],
        "train_recordings": len(train),
        "manifest": run.sha(MANIFEST),
        "protocol": run.sha(OUT / "protocol.txt"),
    }


def read(model, sets):
    audit = json.loads((OUT / "write.json").read_text())
    assert (
        run.sha(MANIFEST) == audit["manifest"]
        and run.sha(OUT / "protocol.txt") == audit["protocol"]
    )
    assert run.sha(CACHE / "basis.pt") == audit["basis"]
    params = torch.load(
        CACHE / "basis.pt", map_location=model.device, weights_only=True
    )
    coords = coordinates()
    rows = []
    for domain, clips in sets.items():
        for c in clips:
            path = c["path"]
            assert run.sha(filenames(c)) == audit["records"][path]
            records = torch.load(
                filenames(c), map_location=model.device, weights_only=True
            )
            assert (
                records.shape == (6, 4, audit["width"])
                and records.dtype == torch.bfloat16
            )
            seq = decode(records[0], params)
            questions = [s + run.SUFFIX[o] for s in c["stems"] for o in (0, 1)]
            for length, features in [(64, seq), (4, temporal_means(seq, 4))]:
                scores = model.read([features] * 4, questions)
                assert torch.isfinite(scores).all()
                for j, (a, b) in enumerate(scores.tolist()):
                    target, layout = divmod(j, 2)
                    for i, seed in enumerate(SEEDS):
                        scalar = float(records[2 * i + target, 0, 0])
                        assert scalar == float(
                            torch.tensor(
                                coords[seed][path, target], dtype=torch.bfloat16
                            )
                        )
                        rows.append(
                            {
                                "domain": domain,
                                "group": c["group"],
                                "path": path,
                                "target": target,
                                "layout": layout,
                                "seed": seed,
                                "positions": length,
                                "A": a,
                                "B": b,
                                "scalar": scalar,
                            }
                        )
    with (OUT / "read.csv.part").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "read.csv.part").replace(OUT / "read.csv")
    return {
        "write": run.sha(OUT / "write.json"),
        "scores": run.sha(OUT / "read.csv"),
        "rows": len(rows),
    }


@torch.inference_mode()
def evaluate(name, stage):
    assert name == "voxtral" and stage in ("write", "read", "opus")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(17)
    model = Writer(name)
    if stage == "opus":
        from .opus import read as read_waveform

        read_waveform(model, run.SUFFIX)
        return
    manifest = json.loads(MANIFEST.read_text())
    sets = {dom: manifest[dom] for dom in ("ESC", "DESED")}
    clips = [c for group in sets.values() for c in group]
    assert len(set(map(filenames, clips))) == len(clips) == 256
    audit = write(model, clips) if stage == "write" else read(model, sets)
    dest = OUT / (stage + ".json")
    dest.with_suffix(".part").write_text(json.dumps(audit, indent=2) + "\n")
    dest.with_suffix(".part").replace(dest)
    print(name, stage, "complete", flush=True)
