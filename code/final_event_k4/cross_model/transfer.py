"""Common K=4 training and same-latent redirection protocol."""

import csv
import hashlib
import json
import os
from pathlib import Path

import torch
import run

ROOT = run.ROOT


def load_sets():
    transfer = ROOT / "query_transfer"
    sets = json.loads((transfer / "manifest.json").read_text())
    urban = json.loads((transfer / "urban/manifest.json").read_text())
    for level in (0, 6):
        sets[f"Urban{level}"] = [c for c in urban if c["db"] == level]
    sets["DogEngine"] = json.loads((transfer / "replication/manifest.json").read_text())
    return sets


@torch.no_grad()
def evaluate(x, sets, dest, arm):
    rows = []
    for domain, clips in sets.items():
        for c in clips:
            stems = c["stems"]
            prompts = [s + run.SUFFIX[o] for o in (0, 1) for s in stems]
            if arm == "writer":
                z = list(x.write(c["path"], stems).unbind())
                hashes = [run.tensor_id(v) for v in z]
                conditions = (("matched", [0, 1]), ("redirect", [1, 0]))
            else:
                z = [x.audio(c["path"])] * 2
                hashes = ["", ""]
                conditions = (("base", [0, 1]),)
            for mode, writer_ids in conditions:
                logits = x.read([z[i] for i in writer_ids] * 2, prompts)
                assert torch.isfinite(logits).all()
                for j, (a, b) in enumerate(logits.tolist()):
                    t, o = j % 2, j // 2
                    w = writer_ids[t]
                    rows.append(
                        dict(
                            dataset=domain,
                            seed=run.SEED,
                            arm=arm,
                            mode=mode,
                            group=c["group"],
                            path=c["path"],
                            target=t,
                            category=c["names"][t],
                            truth=c["bits"][t],
                            other_truth=c["bits"][1 - t],
                            layout=o,
                            pred_yes=int((b > a) == bool(o)),
                            A=a,
                            B=b,
                            writer=w if arm == "writer" else "",
                            latent_hash=hashes[w],
                        )
                    )
        print("scored", arm, domain, len(clips), flush=True)
    dst = dest / f"{arm}.csv"
    with dst.with_suffix(".part").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    dst.with_suffix(".part").replace(dst)


def run_transfer(experiment_class, out, revision):
    from tqdm import tqdm

    tqdm.monitor_interval = 0
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(run.SEED)
    dest = out / str(run.SEED)
    dest.mkdir(parents=True, exist_ok=True)
    train = json.loads((ROOT / "clips.json").read_text())["train"]
    sets = load_sets()
    wave_hashes = {
        p: h
        for domain in json.loads((ROOT / "waveform_sha256.json").read_text()).values()
        for p, h in domain.items()
    }
    paths = {c["path"] for items in [train, *sets.values()] for c in items}
    assert all(run.sha(Path(p)) == wave_hashes[p] for p in paths)
    schedule = run.make_schedule(train)
    original = ROOT if run.SEED == 17 else ROOT / f"seed-{run.SEED}"
    qwen = json.loads((original / "run.json").read_text())
    sched = hashlib.sha256(json.dumps(schedule).encode()).hexdigest()
    assert sched == qwen["schedule_sha256"] and len(schedule) == 384
    meta = dict(
        revision=revision,
        seed=run.SEED,
        k=4,
        protocol_sha256=run.sha(out / "protocol.txt"),
        clips_sha256=run.sha(ROOT / "clips.json"),
        schedule_sha256=sched,
        verified_waveforms=len(paths),
        gpu=torch.cuda.get_device_name(),
        physical_gpu=os.environ["CUDA_VISIBLE_DEVICES"],
    )
    x = experiment_class()
    checks = x.verify_native(train[0])
    with torch.no_grad():
        probes = train[::12]
        h = torch.cat([x.write(c["path"], [None])[0] for c in probes])
        a = torch.cat([x.audio(c["path"]).float() for c in probes])
        x.w.scale.copy_(
            a.square().mean(0).sqrt() / h.square().mean(0).sqrt().clamp_min(1e-6)
        )
    ckpt = dest / "question.pt"
    info = dest / "run.json"
    if info.exists():
        data = json.loads(info.read_text())
        assert (
            all(data[k] == v for k, v in meta.items())
            and run.sha(ckpt) == data["training"]["checkpoint_sha256"]
        )
        x.w.load_state_dict(torch.load(ckpt, weights_only=True))
    else:
        initial = {k: v.detach().clone() for k, v in x.w.state_dict().items()}
        trained = run.train(x, train, "question", schedule, initial, output_dir=dest)
        data = dict(
            **meta,
            **checks,
            width=x.w.scale.numel(),
            trainable_parameters=sum(p.numel() for p in x.w.parameters()),
            training=trained,
        )
        tmp = info.with_suffix(".part")
        tmp.write_text(json.dumps(data, indent=2))
        tmp.replace(info)
    for arm in ("writer", "full") if run.SEED == 17 else ("writer",):
        evaluate(x, sets, dest, arm)
