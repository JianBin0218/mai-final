"""Matched, one-sided repairs of a pretrained four-vector memory interface."""

import csv
import hashlib
import json
import os
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

# Initialize pandas before run adds the repository's historical bottleneck.py
# to sys.path; pandas has an unrelated optional dependency with that name.
import pandas  # noqa: F401
import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

ROOT = Path("final_event_k4")
sys.path.insert(0, str(ROOT.resolve()))
import run

sys.path.insert(0, str((ROOT / "cross_model").resolve()))
from transfer import load_sets

OUT = ROOT / "repair"
SIDES = ("writer", "reader")


def configure():
    tqdm.monitor_interval = 0
    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(run.SEED)


def load_model(name):
    if name == "qwen":
        src = ROOT if run.SEED == 17 else ROOT / f"seed-{run.SEED}"
        meta = json.loads((src / "run.json").read_text())
        assert (
            json.loads(
                (Path(os.environ["MAI_MODEL_DIR"]) / "manifest.json").read_text()
            )["sha"]
            == meta["model_revision"]
        )
        expected = meta["train"]["question"]["checkpoint_sha256"]
        x = run.Experiment()
    elif name == "dasheng":
        sys.path.insert(0, str((ROOT / "third_model").resolve()))
        from run_dasheng import DashengExperiment, REV

        src = ROOT / "third_model" / str(run.SEED)
        meta = json.loads((src / "run.json").read_text())
        assert meta["revision"] == REV
        expected = meta["training"]["checkpoint_sha256"]
        x = DashengExperiment()
    else:
        raise ValueError(name)
    assert run.sha(src / "question.pt") == expected
    x.w.load_state_dict(torch.load(src / "question.pt", weights_only=True))
    x.w.requires_grad_(False)
    assert not any(p.requires_grad for p in x.m.lm.parameters())
    return x, meta, expected


class Update(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.down = nn.Linear(
            linear.in_features, 1, bias=False, device=linear.weight.device
        )
        self.up = nn.Linear(
            1, linear.out_features, bias=False, device=linear.weight.device
        )
        nn.init.zeros_(self.up.weight)

    def hook(self, module, args, out):
        return out + self.up(self.down(args[0].float())).to(out.dtype)


class SideRepair(nn.Module):
    def __init__(self, x):
        super().__init__()
        layers = x.m.lm.model.layers
        self.indices = [len(layers) * i // 4 for i in (1, 2, 3)]
        self.updates = nn.ModuleList(
            Update(layers[i].self_attn.q_proj) for i in self.indices
        )

    @contextmanager
    def active(self, x, enabled):
        handles = []
        try:
            if enabled:
                for i, u in zip(self.indices, self.updates):
                    handles.append(
                        x.m.lm.model.layers[i].self_attn.q_proj.register_forward_hook(
                            u.hook
                        )
                    )
            yield
        finally:
            for h in handles:
                h.remove()


def write(x, repair, side, path, stems):
    # Populate the causal audio prefix without any intervention on either arm.
    x.prefix(path)
    with repair.active(x, side == "writer"):
        return x.write(path, stems)


def read(x, repair, side, z, texts):
    with repair.active(x, side == "reader"):
        return x.read(z, texts)


def initialize_arm(x, seed):
    torch.manual_seed(seed)
    return SideRepair(x)


def train(x, side, repair, clips, schedule, dest):
    opt = torch.optim.AdamW(repair.parameters(), lr=0.001, weight_decay=0)
    visits = Counter()
    bank = {}
    losses = []
    for i, layouts in schedule:
        c = clips[i]
        qs = c["questions"]
        stems = [q["stem"] for q in qs]
        prompts = [s + run.SUFFIX[o] for s, o in zip(stems, layouts)]
        a = (i + visits[i]) % 2
        b = 2 + (a ^ (c["group"] % 2))
        ids = list(range(4))
        ids[a], ids[b] = ids[b], ids[a]
        visits[i] += 1
        if side == "reader":
            if i not in bank:
                with torch.no_grad():
                    bank[i] = write(x, repair, side, c["path"], stems)
            z = bank[i]
        else:
            z = write(x, repair, side, c["path"], stems)
        out = read(x, repair, side, z[ids], prompts)
        target = torch.tensor(
            [o if q["yes"] else 1 - o for q, o in zip(qs, layouts)], device=x.device
        )
        loss = F.cross_entropy(out, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(repair.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
    assert len(losses) == 384 and set(visits.values()) == {2}
    run.save(repair.state_dict(), dest / f"{side}.pt")
    return [sum(losses[i : i + 48]) / 48 for i in range(0, 384, 48)]


@torch.no_grad()
def evaluate(x, repairs, sets, dest):
    rows = []
    for domain, clips in sets.items():
        for c in clips:
            stems = c["stems"]
            prompts = [q + run.SUFFIX[o] for o in (0, 1) for q in stems]
            base_z = x.write(c["path"], stems)
            for side in ("original", *SIDES):
                r = repairs["writer" if side == "original" else side]
                z = write(x, r, side, c["path"], stems) if side == "writer" else base_z
                hashes = [run.tensor_id(s) for s in z]
                for mode, ids in (("matched", [0, 1]), ("redirect", [1, 0])):
                    logits = read(x, r, side, z[ids * 2], prompts)
                    assert torch.isfinite(logits).all()
                    for j, (a, b) in enumerate(logits.tolist()):
                        t, o = j % 2, j // 2
                        w = ids[t]
                        rows.append(
                            dict(
                                dataset=domain,
                                seed=run.SEED,
                                arm=side,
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
                                writer=w,
                                latent_hash=hashes[w],
                            )
                        )
    p = dest / "scores.csv"
    with p.with_suffix(".part").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    p.with_suffix(".part").replace(p)


def main(name):
    configure()
    dest = OUT / name / str(run.SEED)
    dest.mkdir(parents=True, exist_ok=True)
    train_clips = json.loads((ROOT / "clips.json").read_text())["train"]
    sets = load_sets()
    waves = {
        p: h
        for g in json.loads((ROOT / "waveform_sha256.json").read_text()).values()
        for p, h in g.items()
    }
    paths = {c["path"] for clips in (train_clips, *sets.values()) for c in clips}
    assert len(paths) == 880 and all(run.sha(Path(p)) == waves[p] for p in paths)
    x, meta, source = load_model(name)
    schedule = run.make_schedule(train_clips)
    sched = hashlib.sha256(json.dumps(schedule).encode()).hexdigest()
    assert sched == meta["schedule_sha256"]
    repairs = {s: initialize_arm(x, run.SEED) for s in SIDES}
    assert all(
        torch.equal(v, repairs["reader"].state_dict()[k])
        for k, v in repairs["writer"].state_dict().items()
    )
    with torch.no_grad():
        c = train_clips[0]
        stems = [q["stem"] for q in c["questions"]]
        z = x.write(c["path"], stems)
        prompts = [s + run.SUFFIX[0] for s in stems]
        base = x.read(z, prompts)
        for s, r in repairs.items():
            before = write(x, r, s, c["path"], stems)
            assert torch.equal(z, before) and torch.equal(
                base, read(x, r, s, before, prompts)
            )
    for s, r in repairs.items():
        path = dest / f"{s}.json"
        details = dict(
            model=name,
            seed=run.SEED,
            side=s,
            schedule=sched,
            source=source,
            protocol=run.sha(OUT / "protocol.txt"),
            parameters=sum(p.numel() for p in r.parameters()),
            layers=r.indices,
            steps=384,
        )
        if path.exists():
            saved = json.loads(path.read_text())
            assert all(saved[k] == v for k, v in details.items()) and saved[
                "checkpoint"
            ] == run.sha(dest / f"{s}.pt")
            r.load_state_dict(torch.load(dest / f"{s}.pt", weights_only=True))
        else:
            details["loss_by_48"] = train(x, s, r, train_clips, schedule, dest)
            details["checkpoint"] = run.sha(dest / f"{s}.pt")
            tmp = path.with_suffix(".part")
            tmp.write_text(json.dumps(details, indent=2) + "\n")
            tmp.replace(path)
    evaluate(x, repairs, sets, dest)
    print("Completed", name, run.SEED, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
