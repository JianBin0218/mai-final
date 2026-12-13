"""Write and read stages run in separate processes."""

import json
import sys
from pathlib import Path

import torch

from codec import decode, fit_basis, pack, read_record, temporal_means
from report_store import BASE, MANIFEST, OUT, STUDY, clips, gate_decision, verify_write

sys.path.insert(0, str((BASE / "repair").resolve()))
from experiment import configure, load_model, run
from relation import save


def persist(payload, path):
    run.save({k: v.cpu() for k, v in payload.items()}, path)


def basis(name, model, fit):
    path = STUDY / name / "basis.pt"
    if fit:
        assert not path.exists()
        train = json.loads((BASE / "clips.json").read_text())["train"]
        known = json.loads((BASE / "waveform_sha256.json").read_text())["esc"]
        assert (
            len({c["group"] for c in train}) == 48
            and len({c["path"] for c in train}) == 192
        )
        assert all(run.sha(Path(c["path"])) == known[c["path"]] for c in train)
        params = fit_basis(model.audio(c["path"]) for c in train)
        persist(params, path)
    return torch.load(path, map_location=model.device, weights_only=True)


def gate(name, model):
    rows = []
    for c in clips("dev"):
        assert run.sha(Path(c["path"])) == c["sha256"]
        full = model.audio(c["path"])
        for arm, seq in [("full", full), ("text", None)]:
            scores = native(model, seq, c)
            rows.extend(
                make_rows(c, arm, run.tensor_id(seq) if seq is not None else "", scores)
            )
    dest = OUT / name
    save(rows, dest / "gate.csv")
    (dest / "gate.json").write_text(json.dumps(gate_decision(name), indent=2) + "\n")


def native(model, seq, c):
    prompts = [c[k] + run.SUFFIX[o] for k in ("writer", "followup") for o in (0, 1)]
    vals = model.read([seq] * 4, prompts)
    assert torch.isfinite(vals).all()
    return vals.tolist()


def make_rows(c, arm, h, scores):
    assert len(scores) == 4
    return [
        dict(
            id=c["id"],
            group=c["group"],
            seed=run.SEED,
            old=c["old"],
            new=c["new"],
            arm=arm,
            hash=h,
            question=("matched", "followup")[i // 2],
            layout=i % 2,
            A=a,
            B=b,
        )
        for i, (a, b) in enumerate(scores)
    ]


def write(name, model, source):
    folder = OUT / name
    dest = folder / str(run.SEED)
    dest.mkdir(exist_ok=True)
    params = basis(
        name, model, fit=run.SEED == 17 and not (STUDY / name / "basis.pt").exists()
    )
    axis_path = BASE / "decision_axis" / name / str(run.SEED) / "axis.pt"
    axis = torch.load(axis_path, map_location=model.device, weights_only=True)
    assert (
        run.sha(axis_path)
        == json.loads((axis_path.parent / "audit.json").read_text())["axis_sha256"]
    )
    records, cached, rows = {}, {}, []
    for c in clips("test"):
        assert run.sha(Path(c["path"])) == c["sha256"]
        z = model.write(c["path"], [c["writer"]])[0]
        full = model.audio(c["path"])
        means = temporal_means(full, 64)
        score = z.flatten().dot(axis["axis"]) - axis["threshold"]
        code = pack(means, score, params)
        records[c["id"]] = code.cpu()
        for arm, seq in [("writer", z)] + (
            [("full", full), ("pool4", temporal_means(full, 4)), ("means64", means)]
            if run.SEED == 17
            else []
        ):
            values = native(model, seq, c)
            rows.extend(make_rows(c, arm, run.tensor_id(seq), values))
            if arm == "full":
                first, second = values[:2]
                alt = code.clone()
                alt[0, 0] = (first[0] - first[1] + second[1] - second[0]) / 2
                cached[c["id"]] = alt.cpu()
    persist(records, dest / "records.pt")
    if cached:
        persist(cached, folder / "cached_full.pt")
    save(rows, dest / "baselines.csv")
    meta = dict(
        seed=run.SEED,
        source=source,
        axis=run.sha(axis_path),
        basis=run.sha(STUDY / name / "basis.pt"),
        manifest=run.sha(MANIFEST),
        protocol=run.sha(OUT / "protocol.txt"),
        records=run.sha(dest / "records.pt"),
        baselines=run.sha(dest / "baselines.csv"),
        cached_full=run.sha(folder / "cached_full.pt"),
    )
    (dest / "write.json").write_text(json.dumps(meta, indent=2) + "\n")


def read(name, model):
    folder = OUT / name
    dest = folder / str(run.SEED)
    verify_write(name, run.SEED)
    params = basis(name, model, fit=False)
    records = torch.load(dest / "records.pt", map_location="cpu", weights_only=True)
    cached = torch.load(
        folder / "cached_full.pt", map_location="cpu", weights_only=True
    )
    items = clips("test")
    lookup = {(c["group"], c["old"], c["new"]): c["id"] for c in items}
    assert set(records) == set(cached) == {c["id"] for c in items}
    predictions, rows = {}, []

    def acoustic_read(record, query):
        key = (run.tensor_id(record.flatten()[1:]), query)
        if key not in predictions:
            seq = decode(record.to(model.device), params)
            logits = model.read([seq] * 2, [query + run.SUFFIX[o] for o in (0, 1)])
            assert torch.isfinite(logits).all()
            predictions[key] = logits.tolist()
        return predictions[key]

    for c in items:
        cid = c["id"]
        code = records[cid]
        assert torch.equal(code.flatten()[1:], cached[cid].flatten()[1:])
        swapped = records[lookup[c["group"], c["old"], 1 - c["new"]]].clone()
        swapped[0, 0] = code[0, 0]
        for arm, rec in [
            ("packed", code),
            ("swap", swapped),
            ("acoustic", code),
            ("cached_full", cached[cid]),
        ]:
            values = []
            for query in [c["writer"], c["followup"]]:
                values.extend(
                    read_record(
                        rec,
                        c["writer"],
                        query,
                        acoustic_read,
                        force_acoustic=arm == "acoustic",
                    )
                )
            rows.extend(make_rows(c, arm, run.tensor_id(rec), values))
    save(rows, dest / "reads.csv")
    (dest / "read.json").write_text(
        json.dumps(
            dict(
                scores=run.sha(dest / "reads.csv"), write=run.sha(dest / "write.json")
            ),
            indent=2,
        )
        + "\n"
    )


@torch.no_grad()
def main(name, stage):
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    if stage != "gate":
        assert gate_decision(name) == json.loads((folder / "gate.json").read_text())
        assert gate_decision(name)["passed"]
    configure()
    model, _, source = load_model(name)
    if stage == "gate":
        gate(name, model)
    elif stage == "write":
        write(name, model, source)
    elif stage == "read":
        read(name, model)
    else:
        raise ValueError(stage)
    print(name, stage, run.SEED, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
