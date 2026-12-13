"""Paired readout of one writer latent; replay standalone archives in live seven-turn sessions."""

import csv
import importlib.util
import json
import os
from pathlib import Path
import random
import struct
import sys
import time

import pandas
import torch
from questions import turns

ROOT = Path("final_event_k4")
OUT = ROOT / "opus_dialog"
BASE = ROOT / "opus_confirm"
CACHE = ROOT / "cache/opus_dialog"
spec = importlib.util.spec_from_file_location("opus_parent", BASE / "experiment.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
sys.path.insert(0, str((ROOT / "split_store").resolve()))
from router import classify


def save_json(path, obj):
    part = path.with_suffix(".part")
    part.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    part.replace(path)


def save_rows(path, rows):
    part = path.with_suffix(".part")
    with part.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    part.replace(path)


def timed(fn, gpu=True):
    if gpu:
        torch.cuda.synchronize()
    start = time.perf_counter_ns()
    result = fn()
    if gpu:
        torch.cuda.synchronize()
    return result, (time.perf_counter_ns() - start) / 1e6


def bf(value):
    return value.to(torch.bfloat16).reshape(1).cpu().view(torch.uint8).numpy().tobytes()


def prepares(x):
    x.audio.cache_clear()
    if hasattr(x, "prefix"):
        x.prefix.cache_clear()


def write(name, x, clips):
    states = old.frozen(name, x)
    folder = OUT / name
    store = CACHE / name
    store.mkdir(parents=True, exist_ok=True)
    rows = []
    hashes = {}
    parent = json.loads((BASE / name / "pack.json").read_text())
    x.w.load_state_dict(states[17][0])
    warm = json.loads((ROOT / "clips.json").read_text())["train"][0]
    q = warm["questions"][0]["stem"]
    z = x.write(warm["path"], [q])[0]
    x.read([z, z], [q + old.run.SUFFIX[o] for o in (0, 1)])
    for i, c in enumerate(clips):
        cid = c["id"]
        q = c["writer"]
        assert old.filehash(Path(c["path"])) == c["sha256"]
        p = old.CACHE / "streams" / (cid + "-split.ogg")
        blob = p.read_bytes()
        qs = [q + old.run.SUFFIX[o] for o in (0, 1)]
        x.template(q)
        for prompt in qs:
            x.template(prompt)
        for s in old.SEEDS:
            state, axis, _ = states[s]
            x.w.load_state_dict(state)
            prepares(x)
            z, writer_ms = timed(lambda: x.write(c["path"], [q])[0])

            def coordinate():
                return bf(z.flatten().dot(axis["axis"]) - axis["threshold"])

            def direct():
                logits = x.read([z, z], qs)
                assert torch.isfinite(logits).all()
                return bf(
                    ((logits[0, 0] - logits[0, 1]) + (logits[1, 1] - logits[1, 0]))
                    * 0.5
                )

            methods = (("axis", coordinate), ("direct", direct))
            if i % 2:
                methods = methods[::-1]
            head = {}
            ms = {}
            for key, fn in methods:
                head[key], ms[key] = timed(fn)

            def packet(header):
                return header + q.encode() + b"\0" + blob

            axis_pkt, ma = timed(lambda: packet(head["axis"]), False)
            direct_pkt, md = timed(lambda: packet(head["direct"]), False)
            archived = (old.CACHE / name / f"{cid}-{s}.bin").read_bytes()
            assert old.sha(archived) == parent["records"][cid][str(s)]
            assert (
                archived == axis_pkt
                and len(axis_pkt) == len(direct_pkt) <= 24576
                and axis_pkt[2:] == direct_pkt[2:]
            )
            dest = store / f"{cid}-{s}.bin"
            dest.write_bytes(direct_pkt)
            hashes[dest.name] = old.sha(direct_pkt)
            rows.append(
                dict(
                    id=cid,
                    seed=s,
                    writer_ms=writer_ms,
                    axis_ms=ms["axis"] + ma,
                    direct_ms=ms["direct"] + md,
                    axis=head["axis"].hex(),
                    direct=head["direct"].hex(),
                )
            )
    save_rows(folder / "write.csv", rows)
    return dict(
        records=hashes,
        raw=old.filehash(folder / "write.csv"),
        parent=old.filehash(BASE / name / "pack.json"),
    )


class VoxText:
    def __init__(self, x):
        self.x = x

    def read(self, memories, prompts):
        assert all(m is None for m in memories)
        return torch.tensor([self.x.native.logits(None, q)[:2] for q in prompts])


def native(x, features, q):
    qs = [q + old.run.SUFFIX[o] for o in (0, 1)]
    logits = x.read([features, features], qs).tolist()
    assert all(abs(v) < float("inf") for row in logits for v in row)
    return tuple(int((b > a) == bool(o)) for o, (a, b) in enumerate(logits))


def sign(packet):
    return struct.unpack("<f", b"\0\0" + packet[:2])[0] > 0


def read(name, x, clips):
    folder = OUT / name
    files = json.loads((folder / "write.json").read_text())
    parent = json.loads((BASE / name / "pack.json").read_text())
    streams = json.loads((BASE / "streams.json").read_text())
    text = VoxText(x) if name == "voxtral" else x
    # Warm native and relation paths on non-test text and training audio.
    warm = json.loads((ROOT / "clips.json").read_text())["train"][0]
    native(x, x.audio(warm["path"]), "Can you hear a sound?")
    classify(text, "Is a sound present?", "Is this clip silent?", old.run.SUFFIX)
    for q in sorted({q for c in clips for _, q, *_ in turns(c)}):
        for o in (0, 1):
            x.template(q + old.run.SUFFIX[o])
    pairs = {}
    routes = []
    rows = []
    costs = []
    for i, c in enumerate(clips):
        cid = c["id"]
        original = c["writer"]
        archives = {}
        pure = (old.CACHE / "streams" / (cid + "-pure.ogg")).read_bytes()
        assert old.sha(pure) == streams[cid]["pure"]["sha256"]
        for s in old.SEEDS:
            f = f"{cid}-{s}.bin"
            axis = (old.CACHE / name / f).read_bytes()
            direct = (CACHE / name / f).read_bytes()
            assert (
                old.sha(axis) == parent["records"][cid][str(s)]
                and old.sha(direct) == files["records"][f]
            )
            assert (
                axis[2:] == direct[2:]
                and axis[2 : axis.index(0, 2)].decode() == original
            )
            archives["axis", s] = axis
            archives["direct", s] = direct
        script = turns(c)
        if "third" in c:
            script.append(("third_event", c["third_query"], "audio", "third", 0))
        for kind, q, gold, _, _ in script:
            key = (original, q)
            if key in pairs:
                continue
            (branch, logits), ms = timed(
                lambda: classify(text, original, q, old.run.SUFFIX), q != original
            )
            pairs[key] = (branch, ms)
            routes.append(
                dict(
                    source=original,
                    query=q,
                    gold=gold,
                    branch=branch,
                    ms=ms,
                    logits=logits,
                )
            )
        # A session has no access to the routing labels. Pure and both split payloads
        # are actually read. The two header types also run independently at seed 17.
        plans = [
            ("pure", "audio"),
            ("axis", "semantic"),
            ("direct", "semantic"),
            ("axis", "exact"),
            ("direct", "exact"),
            ("axis", "audio"),
        ]
        shift = i % len(plans)
        plans = plans[shift:] + plans[:shift]
        acoustic = {}
        for arm, policy in plans:
            feats = None
            rec = pure if arm == "pure" else archives[arm, 17]
            for pos, (kind, q, gold, field, invert) in enumerate(script):

                def step():
                    nonlocal feats
                    if arm == "pure":
                        branch = "audio"
                        payload = rec
                    else:
                        end = rec.index(0, 2)
                        source = rec[2:end].decode()
                        if policy == "semantic":
                            branch = pairs[source, q][0]
                        elif policy == "exact" and q == source:
                            branch = "same"
                        else:
                            branch = "audio"
                        payload = memoryview(rec)[end + 1 :]
                    if branch != "audio":
                        return (int(sign(rec)) ^ int(branch == "opposite"),) * 2, branch
                    if feats is None:
                        feats = old.get_features(x, name, payload)
                    return native(x, feats, q), branch

                (pred, branch), ms = timed(
                    step, False
                )  # native().tolist() synchronizes the GPU.
                extra = (
                    pairs[original, q][1]
                    if policy == "semantic" and q != original
                    else 0.0
                )
                costs.append(
                    dict(
                        id=cid,
                        arm=arm,
                        policy=policy,
                        turn=pos,
                        ms=ms,
                        cold_router_ms=extra,
                    )
                )
                if branch == "audio" and arm != "pure":
                    assert acoustic.setdefault(q, pred) == pred
                for s in old.SEEDS:
                    val = (
                        pred
                        if branch == "audio"
                        else (int(sign(archives[arm, s])) ^ int(branch == "opposite"),)
                        * 2
                    )
                    rows.append(
                        dict(
                            id=cid,
                            group=c["group"],
                            seed=s,
                            turn=pos,
                            kind=kind,
                            arm=arm,
                            policy=policy,
                            branch=branch,
                            truth=int(c[field]) ^ invert,
                            yes0=val[0],
                            yes1=val[1],
                        )
                    )
        for pos, (kind, q, gold, field, invert) in enumerate(script):
            for s in old.SEEDS:
                for arm in ("axis", "direct"):
                    pred = (
                        acoustic[q]
                        if gold == "audio"
                        else (int(sign(archives[arm, s])) ^ int(gold == "opposite"),)
                        * 2
                    )
                    rows.append(
                        dict(
                            id=cid,
                            group=c["group"],
                            seed=s,
                            turn=pos,
                            kind=kind,
                            arm=arm,
                            policy="oracle",
                            branch=gold,
                            truth=int(c[field]) ^ invert,
                            yes0=pred[0],
                            yes1=pred[1],
                        )
                    )
    save_json(folder / "routes.json", routes)
    save_rows(folder / "scores.csv", rows)
    save_rows(folder / "read_costs.csv", costs)
    return {
        k: old.filehash(folder / k)
        for k in ("scores.csv", "read_costs.csv", "routes.json", "write.json")
    }


@torch.inference_mode()
def main(name, stage):
    assert name in ("qwen", "dasheng", "voxtral") and stage in ("write", "read")
    old.configure()
    clips = json.loads((BASE / "manifest.json").read_text())
    third = json.loads((OUT / "third_event.json").read_text())
    for c in clips:
        if c["id"] in third:
            item = third[c["id"]]
            c.update(third=item["third"], third_query=item["query"])
    random.Random(20261220).shuffle(clips)
    (OUT / name).mkdir(exist_ok=True)
    x = old.get_model(name)
    data = (write if stage == "write" else read)(name, x, clips)
    data.update(
        protocol=old.filehash(OUT / "protocol.txt"),
        questions=old.filehash(OUT / "questions.py"),
        manifest=old.filehash(BASE / "manifest.json"),
        third=old.filehash(OUT / "third_event.json"),
        gpu=torch.cuda.get_device_name(),
        physical_gpu=os.environ["CUDA_VISIBLE_DEVICES"],
    )
    save_json(OUT / name / (stage + ".json"), data)
    print(name, stage, "verified", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
