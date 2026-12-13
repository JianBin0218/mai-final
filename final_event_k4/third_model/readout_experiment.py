"""Fit the original single-recording decoder on the frozen MiDashengLM memories."""

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from run_dasheng import DashengExperiment, OUT, REV, run

sys.path.insert(0, str((run.ROOT / "cross_model").resolve()))
sys.path.insert(0, str((run.ROOT / "query_transfer").resolve()))
from transfer import load_sets
from single_clip.decoder import fit_bank, save_bank, score_one

DEST = OUT / "readout"


def pooled(model, path):
    values = model.audio(path).T.float()[None]
    return F.adaptive_avg_pool1d(values, 4)[0].T.cpu().numpy()


@torch.no_grad()
def main():
    tqdm.monitor_interval = 0
    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    seed = run.SEED
    torch.manual_seed(seed)
    source = OUT / str(seed)
    dest = DEST / str(seed)
    dest.mkdir(exist_ok=True, parents=True)
    meta = json.loads((source / "run.json").read_text())
    assert meta["revision"] == REV and meta["k"] == 4 and meta["seed"] == seed
    ckpt = source / "question.pt"
    fingerprint = run.sha(ckpt)
    assert meta["training"]["checkpoint_sha256"] == fingerprint
    train = json.loads((run.ROOT / "clips.json").read_text())["train"]
    sets = load_sets()
    waves = {
        p: h
        for m in json.loads((run.ROOT / "waveform_sha256.json").read_text()).values()
        for p, h in m.items()
    }
    paths = {c["path"] for clips in [train, *sets.values()] for c in clips}
    assert len(paths) == 880 and all(run.sha(Path(p)) == waves[p] for p in paths)
    x = DashengExperiment()
    x.w.load_state_dict(torch.load(ckpt, weights_only=True))
    x.w.requires_grad_(False)
    states, pools = [], []
    for clip in train:
        stems = [q["stem"] for q in clip["questions"]]
        states.append(x.write(clip["path"], stems).cpu().numpy())
        pools.append(pooled(x, clip["path"]))
    bank = fit_bank(
        seed,
        train,
        np.stack(states).reshape(len(train), 4, -1),
        np.stack(pools).reshape(len(train), -1),
        np.array(fingerprint),
    )
    save_bank(dest / "decoder.npz", bank)
    print("Fitted", len(bank["labels"]), "training-only event readouts", flush=True)
    native = {}
    with (source / "writer.csv").open() as f:
        for r in csv.DictReader(f):
            if r["mode"] == "redirect":
                key = (r["dataset"], r["path"], int(r["target"]), int(r["layout"]))
                assert key not in native and int(r["seed"]) == seed
                native[key] = r

    rows = []
    checked = 0
    for domain, clips in sets.items():
        for c in clips:
            path = c["path"]
            projected = pooled(x, path)
            zs = x.write(path, c["stems"])
            for t, stem in enumerate(c["stems"]):
                w = 1 - t
                z = zs[w]
                assert z.shape == (4, meta["width"])
                h = run.tensor_id(z)
                archived = [native.pop((domain, path, t, o)) for o in (0, 1)]
                for a in archived:
                    assert (
                        a["latent_hash"],
                        int(a["writer"]),
                        int(a["truth"]),
                        a["category"],
                    ) == (h, w, c["bits"][t], c["names"][t])
                checked += 1
                if stem not in bank["labels"]:
                    continue
                rows.append(
                    dict(
                        seed=seed,
                        domain=domain,
                        group=c["group"],
                        fold=c.get("fold", 0),
                        clip=path,
                        target=c["names"][t],
                        reader_stem=stem,
                        writer=w,
                        truth=c["bits"][t],
                        writer_truth=c["bits"][w],
                        latent_hash=h,
                        ridge=score_one(bank, "ridge", stem, z.cpu().numpy()),
                        midpoint=score_one(bank, "midpoint", stem, z.cpu().numpy()),
                        pool=score_one(bank, "pool", stem, projected),
                        native_yes_fraction=sum(int(a["pred_yes"]) for a in archived)
                        / 2,
                    )
                )
        print("Verified memories and scored", domain, len(clips), flush=True)
    assert not native and checked == 1376
    tmp = dest / "predictions.part"
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(dest / "predictions.csv")
    audit = dict(
        seed=seed,
        writer_sha256=fingerprint,
        decoder_sha256=run.sha(dest / "decoder.npz"),
        raw_native_sha256=run.sha(source / "writer.csv"),
        predictions_sha256=run.sha(dest / "predictions.csv"),
        protocol_sha256=run.sha(DEST / "protocol.txt"),
        training_recordings=len(train),
        verified_waveforms=len(paths),
        verified_test_tensors=checked,
        eligible_trials=len(rows),
        classes=len(bank["labels"]),
        physical_gpu=os.environ["CUDA_VISIBLE_DEVICES"],
        gpu=torch.cuda.get_device_name(),
    )
    (dest / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
