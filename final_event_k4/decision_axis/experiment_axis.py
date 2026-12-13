"""Fit a shared scalar decision direction on training quartets; transplant it at readout."""

import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn.functional import normalize

BASE = Path("final_event_k4")
OUT = BASE / "decision_axis"
sys.path.insert(0, str((BASE / "repair").resolve()))
from experiment import configure, load_model, run
from relation import save


def fit(x, train):
    diffs = defaultdict(list)
    mids = []
    for c in train:
        qs = c["questions"]
        z = x.write(c["path"], [q["stem"] for q in qs]).flatten(1)
        for j in (0, 2):
            assert qs[j]["yes"] != qs[j + 1]["yes"]
            diffs[c["group"]].append((z[j] - z[j + 1]) * (1 if qs[j]["yes"] else -1))
            mids.append((z[j] + z[j + 1]) * 0.5)
    assert len(diffs) == 48 and all(len(v) == 8 for v in diffs.values())
    v = torch.stack([torch.stack(diffs[g]).mean(0) for g in sorted(diffs)])
    axis = normalize(v.mean(0), dim=0)
    signs = [1, -1] * 24
    random.Random(20261211).shuffle(signs)
    sham = (v * torch.tensor(signs, device=v.device)[:, None]).mean(0)
    sham = normalize(sham - axis * sham.dot(axis), dim=0)
    assert abs(float(sham.dot(axis))) < 1e-5 and abs(float(sham.norm()) - 1) < 1e-5
    half = float(
        normalize(v[::2].mean(0), dim=0).dot(normalize(v[1::2].mean(0), dim=0))
    )
    return axis, sham, torch.stack(mids).mean(0).dot(axis), half


def datasets(name, include_external=True):
    manifest = json.loads((BASE / "query_transfer/manifest.json").read_text())
    sets = {}
    for dom in ("ESC", "DESED"):
        by = defaultdict(list)
        for c in manifest[dom]:
            by[c["group"]].append(
                dict(path=c["path"], stems=c["stems"], bits=c["bits"], writers=(0, 1))
            )
        sets[dom] = by
    folder = BASE / "confirm"
    if include_external and json.loads((folder / name / "gate.json").read_text())["passed"]:
        by = defaultdict(list)
        for c in json.loads((folder / "manifest.json").read_text())["test"]:
            by[c["group"]].append(
                dict(
                    path=c["path"],
                    stems=[c["writer"], c["followup"]],
                    bits=[c["old"], c["new"]],
                    writers=(0,),
                )
            )
        sets["FSD50K"] = by
    return sets


@torch.no_grad()
def main(name):
    configure()
    x, _, source = load_model(name)
    score_axis(name, x, source)


@torch.no_grad()
def score_axis(name, x, source, *, output=OUT, include_external=True, writer_seed=None):
    seed = run.SEED if writer_seed is None else writer_seed
    dest = output / name / str(seed)
    dest.mkdir(exist_ok=True, parents=True)
    train = json.loads((BASE / "clips.json").read_text())["train"]
    sums = {
        p: h
        for group in json.loads((BASE / "waveform_sha256.json").read_text()).values()
        for p, h in group.items()
    }
    sums.update(
        {
            c["path"]: c["sha256"]
            for c in json.loads((BASE / "confirm/manifest.json").read_text())["test"]
        }
    )
    sets = datasets(name, include_external)
    paths = {c["path"] for c in train} | {
        c["path"] for grp in sets.values() for items in grp.values() for c in items
    }
    assert all(run.sha(Path(p)) == sums[p] for p in paths)
    d, s, threshold, half = fit(x, train)
    run.save(
        dict(axis=d.cpu(), sham=s.cpu(), threshold=threshold.cpu()), dest / "axis.pt"
    )
    rows = []
    for domain, groups in sets.items():
        for g, clips in groups.items():
            table = {tuple(c["bits"]): c for c in clips}
            assert len(table) == 4 and len({tuple(c["stems"]) for c in clips}) == 1
            zs = {
                k: x.write(c["path"], [c["stems"][w] for w in c["writers"]])
                for k, c in table.items()
            }
            for k, c in table.items():
                for w in c["writers"]:
                    dk = list(k)
                    dk[w] = 1 - dk[w]
                    dk = tuple(dk)
                    z = zs[k][w]
                    donor = zs[dk][w]
                    delta = (donor - z).reshape(-1)
                    dot = delta.dot(d)
                    moved = z + (dot * d).view_as(z)
                    control = z + (
                        dot.abs() * torch.where(delta.dot(s) >= 0, 1.0, -1.0) * s
                    ).view_as(z)
                    assert torch.isclose(
                        (moved - z).norm(), (control - z).norm(), rtol=5e-4, atol=5e-5
                    )
                    assert torch.isclose(
                        (moved - donor).flatten().dot(d),
                        torch.tensor(0.0, device=d.device),
                        atol=1e-4,
                    )
                    coordinate = z.flatten().dot(d) - threshold
                    prompts = [
                        c["stems"][t] + run.SUFFIX[o]
                        for t in (w, 1 - w)
                        for o in (0, 1)
                    ]
                    mems = {
                        "original": z,
                        "transplant": moved,
                        "sham": control,
                        "donor": donor,
                    }
                    values = x.read(
                        [v for v in mems.values() for _ in prompts], prompts * len(mems)
                    )
                    assert torch.isfinite(values).all()
                    for ai, (arm, v) in enumerate(mems.items()):
                        h = run.tensor_id(v)
                        for j, (a, b) in enumerate(
                            values[ai * 4 : ai * 4 + 4].tolist()
                        ):
                            rows.append(
                                dict(
                                    domain=domain,
                                    group=g,
                                    path=c["path"],
                                    donor=table[dk]["path"],
                                    writer=w,
                                    old=k[w],
                                    new=k[1 - w],
                                    seed=seed,
                                    arm=arm,
                                    question=("matched", "followup")[j // 2],
                                    layout=j % 2,
                                    A=a,
                                    B=b,
                                    hash=h,
                                    coordinate=float(coordinate),
                                    shift=float(dot),
                                    relative_edit=float(
                                        dot.abs() / delta.norm().clamp_min(1e-12)
                                    ),
                                )
                            )
    save(rows, dest / "scores.csv")
    (dest / "audit.json").write_text(
        json.dumps(
            dict(
                source=source,
                seed=seed,
                training_groups=48,
                verified_waveforms=len(paths),
                split_half_cosine=half,
                axis_sha256=run.sha(dest / "axis.pt"),
                protocol=run.sha(OUT / "protocol.txt"),
                scores=run.sha(dest / "scores.csv"),
            ),
            indent=2,
        )
        + "\n"
    )
    print(name, seed, half, len(rows), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
