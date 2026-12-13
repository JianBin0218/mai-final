"""Actual end-to-end reads with paired/rotated arms and an independent acoustic cache per session."""

import csv
import json
import os
import sys
import time
from pathlib import Path

import pandas
import torch
from tasks import OUT, ROOT, prompts
from routing import Router, unpack

sys.path.insert(0, str((ROOT / "opus_dialog").resolve()))
from evaluate import VoxText, bf, classify, native, old, prepares, save_json, save_rows

sys.path.insert(0, str((ROOT / "polarity_transfer").resolve()))
from forms import polarity

SEEDS = (17, 23, 41)
ARMS = ("adaptive", "polarity", "listen")


def ask(name, x, text, router, packet, q, arm, feat, memo):
    margin, source, blob = unpack(packet)
    if arm == "adaptive":
        branch = router.decide(source, q, margin, 17)[0]
    elif arm == "polarity":
        branch = polarity(q, classify(text, source, q, old.run.SUFFIX)[0])
    elif arm == "memoized_polarity":
        branch = memo[source, q]
    else:
        assert arm == "listen"
        branch = "audio"
    encoded = False
    if branch == "audio":
        if feat is None:
            feat = old.get_features(x, name, blob)
            encoded = True
        pred = native(x, feat, q)
    else:
        val = int((margin > 0) ^ (branch == "opposite"))
        pred = (val, val)
    return branch, pred, encoded, feat


def benchmark(name, x, text, router, c, packet, templates, idx):
    costs = []
    waveform_ans = {}
    branches = {}
    memo = {}
    for mode in ("cold", "session"):
        arms = list(ARMS) if mode == "cold" else [*ARMS, "memoized_polarity"]
        k = idx % len(arms)
        arms = arms[k:] + arms[:k]
        if (idx // len(arms)) % 2:
            arms.reverse()
        for arm in arms:
            feat = None
            for t, (role, form, q, inv) in enumerate(templates):
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                b, pred, enc, feat = ask(
                    name,
                    x,
                    text,
                    router,
                    packet,
                    q,
                    arm,
                    feat if mode == "session" else None,
                    memo,
                )
                torch.cuda.synchronize()
                ms = (time.perf_counter_ns() - start) / 1e6
                if arm == "polarity" and mode == "cold":
                    memo[c["writer"], q] = b
                if b == "audio":
                    assert waveform_ans.setdefault(q, pred) == pred
                if arm in ARMS:
                    assert branches.setdefault((arm, q), (b, pred)) == (b, pred)
                else:
                    assert (b, pred) == branches["polarity", q]
                costs.append(
                    dict(
                        id=c["id"],
                        mode=mode,
                        arm=arm,
                        turn=t,
                        branch=b,
                        encoded=int(enc),
                        yes0=pred[0],
                        yes1=pred[1],
                        ms=ms,
                    )
                )
    return costs, waveform_ans, branches


@torch.inference_mode()
def main(name):
    old.configure()
    f = OUT / name
    f.mkdir(exist_ok=True)
    files = [
        OUT / s
        for s in (
            "protocol.txt",
            "tasks.py",
            "routing.py",
            "score.py",
            "manifest.json",
            "streams.json",
            "weights.json",
            "selection.json",
        )
    ]
    files += [
        ROOT / "split_store/router.py",
        ROOT / "polarity_transfer/forms.py",
        ROOT / "route_replication/policy.py",
    ]
    hashes = {str(p): old.filehash(p) for p in files}
    fingerprint = old.sha(json.dumps(hashes, sort_keys=True).encode())
    weights = json.loads((OUT / "weights.json").read_text())
    assert weights["implementation"] == old.filehash(OUT / "routing.py") and weights[
        "protocol"
    ] == old.filehash(OUT / "protocol.txt")
    router = Router(weights, name)
    clips = json.loads((OUT / "manifest.json").read_text())
    streams = json.loads((OUT / "streams.json").read_text())
    x = old.get_model(name)
    states = old.frozen(name, x)
    text = VoxText(x) if name == "voxtral" else x
    warm = json.loads((ROOT / "clips.json").read_text())["train"][0]
    native(x, x.audio(warm["path"]), "Is this sound audible?")
    classify(
        text, "Can you hear something?", "Is this a silent recording?", old.run.SUFFIX
    )
    saves = ROOT / "cache/adaptive_route" / name / fingerprint
    saves.mkdir(parents=True, exist_ok=True)
    rows = []
    costs = []
    headers = []
    for i, c in enumerate(clips):
        cid = c["id"]
        checkpoint = saves / (cid + ".json")
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_text())
        else:
            assert old.filehash(Path(c["path"])) == c["sha256"]
            source = c["writer"]
            blob = (old.CACHE / "streams" / (cid + "-split.ogg")).read_bytes()
            assert old.sha(blob) == streams[cid]["split"]["sha256"]
            packets = {}
            details = []
            for seed, (state, axis, _) in states.items():
                x.w.load_state_dict(state)
                z = x.write(c["path"], [source])[0]
                margin = z.flatten().dot(axis["axis"]) - axis["threshold"]
                assert torch.isfinite(margin) and z.shape[0] == 4
                raw = bf(margin)
                p = raw + source.encode() + b"\0" + blob
                assert len(p) <= 24576
                packets[seed] = p
                details.append(
                    dict(id=cid, seed=seed, header=raw.hex(), packet_sha256=old.sha(p))
                )
            prepares(x)
            questions = prompts(c)
            live, listen, baseline = benchmark(
                name, x, text, router, c, packets[17], questions, i
            )
            decisions = []
            for t, (role, form, q, inv) in enumerate(questions):
                truth = c[role] ^ inv
                for seed in SEEDS:
                    m, src, _ = unpack(packets[seed])
                    b, proposal, gain = router.decide(src, q, m, seed)
                    for arm, branch in (
                        ("adaptive", b),
                        ("relation_only", proposal),
                        ("polarity", baseline["polarity", q][0]),
                        ("listen", "audio"),
                    ):
                        p = (
                            listen[q]
                            if branch == "audio"
                            else (int((m > 0) ^ (branch == "opposite")),) * 2
                        )
                        if seed == 17 and arm in ARMS:
                            assert (branch, p) == baseline[arm, q]
                        decisions.append(
                            dict(
                                id=cid,
                                group=c["group"],
                                turn=t,
                                role=role,
                                form=form,
                                seed=seed,
                                arm=arm,
                                truth=truth,
                                branch=branch,
                                yes0=p[0],
                                yes1=p[1],
                                estimated_gain=gain,
                            )
                        )
            saved = dict(
                fingerprint=fingerprint,
                gpu=os.environ["CUDA_VISIBLE_DEVICES"],
                headers=details,
                costs=live,
                scores=decisions,
            )
            save_json(checkpoint, saved)
        assert saved["fingerprint"] == fingerprint
        rows.extend(saved["scores"])
        costs.extend(saved["costs"])
        headers.extend(saved["headers"])
    for filename, data in [
        ("scores.csv", rows),
        ("timing.csv", costs),
        ("headers.csv", headers),
    ]:
        save_rows(f / filename, data)
        hashes[str(f / filename)] = old.filehash(f / filename)
    save_json(
        f / "audit.json",
        dict(
            hashes=hashes,
            gpus=sorted(
                {
                    json.loads((saves / (c["id"] + ".json")).read_text())["gpu"]
                    for c in clips
                }
            ),
            checkpoints={
                s: [v[2]["source"], v[2]["axis_sha256"]] for s, v in states.items()
            },
        ),
    )
    print(name, "finished", len(clips), "clips", len(costs), "live reads", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
