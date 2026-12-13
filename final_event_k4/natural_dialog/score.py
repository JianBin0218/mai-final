"""Run independent, answer-contingent conversations and matched-history counterfactuals."""

import json
import random
import sys
import os
import time
from pathlib import Path

import pandas
import numpy as np
import torch
from common import OUT, PREV, ROOT, SEEDS, LIVE, ARMS, read, save, sha, transcript

sys.path.insert(0, str(PREV.resolve()))
sys.path.insert(0, str((ROOT / "opus_dialog").resolve()))
from evaluate import old, bf, prepares, save_rows, VoxText, classify

sys.path.insert(0, str((ROOT / "polarity_transfer").resolve()))
from forms import polarity
from routing import Router, text_features, unpack


def relation(router, source, q):
    logits = router.matrix @ text_features(source, q) + router.bias
    v = np.exp(logits - logits.max())
    prob = v / v.sum()
    j = int(prob.argmax())
    return ("audio", "opposite", "same")[j] if prob[j] >= 0.55 else "audio"


def writer_headers(x, states, clips):
    data = {}
    for c in clips:
        cid = c["id"]
        assert sha(Path(c["path"])) == c["sha256"]
        row = {}
        for seed, (state, axis, _) in states.items():
            x.w.load_state_dict(state)
            z = x.write(c["path"], [c["writer"]])[0]
            m = z.flatten().dot(axis["axis"]) - axis["threshold"]
            assert torch.isfinite(m) and z.shape[0] == 4
            row[str(seed)] = bf(m).hex()
        data[cid] = row
        prepares(x)
    return data


def margins_and_donors(headers):
    import struct

    vals = {
        (cid, s): struct.unpack("<f", b"\0\0" + bytes.fromhex(row[str(s)]))[0]
        for cid, row in headers.items()
        for s in SEEDS
    }
    donors = {}
    for s in SEEDS:
        for sign in (False, True):
            ids = sorted(k for k in headers if (vals[k, s] > 0) == sign)
            assert len(ids) > 1
            random.Random(77123 + s + int(sign) * 1000).shuffle(ids)
            donors.update({(k, s): ids[(i + 1) % len(ids)] for i, k in enumerate(ids)})
    return vals, donors


def acoustic(x, feat, prompt):
    logs = x.read([feat, feat], [prompt + old.run.SUFFIX[o] for o in (0, 1)]).tolist()
    assert all(np.isfinite(v) for row in logs for v in row)
    (a, b), (c, d) = logs
    return int((a - b) + (d - c) > 0)


def decide(arm, router, text, source, q, margin, seed, donor, sem_cache, live):
    if arm == "listen":
        return "audio"
    if arm == "polarity":
        key = source, q
        if live or key not in sem_cache:
            sem_cache[key] = polarity(q, classify(text, source, q, old.run.SUFFIX)[0])
        return sem_cache[key]
    if arm == "relation":
        return relation(router, source, q)
    m = margin
    if arm == "median":
        scale = router.fit["scale"][str(seed)]
        m = scale if margin > 0 else -scale
    elif arm == "permuted":
        # Preserve the archived sign even for a zero-valued donor in the No stratum.
        m = abs(donor) if margin > 0 else -abs(donor)
    else:
        assert arm == "full"
    return router.decide(source, q, m, seed)[0]


def evaluate_clip(c, x, name, text, router, headers, vals, donors, blob, index):
    scores = []
    common_rows = []
    sem_cache = {}
    pred_cache = {}
    offline_feat = None
    cost = []
    cid = c["id"]
    source = c["writer"]
    for seed in SEEDS:
        donor = vals[donors[cid, seed], seed]
        packet = bytes.fromhex(headers[cid][str(seed)]) + source.encode() + b"\0" + blob
        assert len(packet) <= 24576
        m = vals[cid, seed]
        paths = {}
        order = list(LIVE)
        k = index % 4
        order = order[k:] + order[:k]
        if index // 4 % 2:
            order.reverse()
        for arm in order + ["median", "permuted"]:
            live = seed == 17 and arm in LIVE
            hist = [(source, int(m > 0))]
            feat = None
            rows = []
            for t, turn in enumerate(c["turns"]):
                prev = hist[-1][1]
                q = turn["yes"] if prev else turn["no"]
                if live:
                    torch.cuda.synchronize()
                    start = time.perf_counter_ns()
                margin, first, audio = unpack(packet)
                b = decide(
                    arm, router, text, first, q, margin, seed, donor, sem_cache, live
                )
                enc = 0
                if b == "audio":
                    prompt = transcript(hist, q)
                    if live:
                        if feat is None:
                            feat = old.get_features(x, name, audio)
                            enc = 1
                        answer = acoustic(x, feat, prompt)
                    elif prompt in pred_cache:
                        answer = pred_cache[prompt]
                    else:
                        if offline_feat is None:
                            offline_feat = old.get_features(x, name, audio)
                        answer = acoustic(x, offline_feat, prompt)
                else:
                    answer = int((margin > 0) ^ (b == "opposite"))
                hist.append((q, answer))
                if live:
                    torch.cuda.synchronize()
                    ms = (time.perf_counter_ns() - start) / 1e6
                    cost.append(
                        dict(
                            id=cid,
                            arm=arm,
                            turn=t,
                            ms=ms,
                            encoded=enc,
                            branch=b,
                            answer=answer,
                        )
                    )
                if b == "audio":
                    assert pred_cache.setdefault(prompt, answer) == answer
                rows.append(
                    dict(
                        id=cid,
                        group=c["group"],
                        seed=seed,
                        arm=arm,
                        turn=t,
                        role=turn["role"],
                        context=int(turn["context"]),
                        query=q,
                        prior_answer=prev,
                        branch=b,
                        answer=answer,
                        truth=c[turn["role"]] ^ turn["invert"],
                    )
                )
            paths[arm] = rows
            scores.extend(rows)
        # Use the direct arm's observed previous answers for every arm, with no gold feedback.
        hist = [(source, int(m > 0))]
        for t, reference in enumerate(paths["listen"]):
            q = reference["query"]
            prompt = transcript(hist, q)
            for arm in (*ARMS, "full_transcript", "relation_transcript"):
                method = arm.removesuffix("_transcript")
                inp = prompt if arm.endswith("_transcript") else q
                b = decide(
                    method, router, text, source, inp, m, seed, donor, sem_cache, False
                )
                ans = (
                    reference["answer"]
                    if b == "audio"
                    else int((m > 0) ^ (b == "opposite"))
                )
                common_rows.append(dict(reference, arm=arm, branch=b, answer=ans))
            hist.append((q, reference["answer"]))
    return dict(scores=scores, common=common_rows, cost=cost)


@torch.inference_mode()
def main(name):
    old.configure()
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    locked = read(OUT / "frozen.json")
    assert all(sha(Path(p)) == h for p, h in locked.items())
    hashes = dict(locked)
    for f in [
        OUT / "manifest.json",
        OUT / "streams.json",
        OUT / "score.py",
        OUT / "frozen.json",
        PREV / "score.py",
        ROOT / "opus_dialog/evaluate.py",
    ]:
        hashes[str(f)] = sha(f)
    stamp = old.sha(json.dumps(hashes, sort_keys=True).encode())
    clips = read(OUT / "manifest.json")
    streams = read(OUT / "streams.json")
    weights = read(PREV / "weights.json")
    router = Router(weights, name)
    x = old.get_model(name)
    states = old.frozen(name, x)
    text = VoxText(x) if name == "voxtral" else x
    cache = ROOT / "cache/natural_dialog" / name / stamp
    cache.mkdir(exist_ok=True, parents=True)
    hp = cache / "writer.json"
    if not hp.exists():
        save(hp, writer_headers(x, states, clips))
    headers = read(hp)
    vals, donors = margins_and_donors(headers)
    warm = read(ROOT / "clips.json")["train"][0]
    acoustic(x, x.audio(warm["path"]), "Was there music?")
    classify(text, "Is anything audible?", "Is it silent?", old.run.SUFFIX)
    scores = []
    controls = []
    times = []
    arch = []
    for i, c in enumerate(clips):
        cid = c["id"]
        part = cache / (cid + ".json")
        blob = (old.CACHE / "streams" / (cid + "-split.ogg")).read_bytes()
        assert old.sha(blob) == streams[cid]["split"]["sha256"]
        if not part.exists():
            saved = evaluate_clip(
                c, x, name, text, router, headers, vals, donors, blob, i
            )
            saved.update(stamp=stamp, gpu=os.environ["CUDA_VISIBLE_DEVICES"])
            save(part, saved)
        r = read(part)
        assert r["stamp"] == stamp
        scores.extend(r["scores"])
        controls.extend(r["common"])
        times.extend(r["cost"])
        for s in SEEDS:
            raw = bytes.fromhex(headers[cid][str(s)])
            arch.append(
                dict(
                    id=cid,
                    seed=s,
                    header=raw.hex(),
                    donor=donors[cid, s],
                    gpu=r["gpu"],
                    packet=old.sha(raw + c["writer"].encode() + b"\0" + blob),
                )
            )
    for file, data in [
        ("scores.csv", scores),
        ("matched.csv", controls),
        ("timing.csv", times),
        ("headers.csv", arch),
    ]:
        save_rows(folder / file, data)
        hashes[str(folder / file)] = sha(folder / file)
    save(
        folder / "audit.json",
        dict(
            hashes=hashes,
            weights={
                s: [v[2]["source"], v[2]["axis_sha256"]] for s, v in states.items()
            },
            gpu=sorted({v["gpu"] for v in arch}),
        ),
    )
    print(
        name,
        "verified",
        len(scores),
        "on-policy answers",
        len(times),
        "timed reads",
        flush=True,
    )


if __name__ == "__main__":
    main(sys.argv[1])
