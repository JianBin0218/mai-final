"""Three frozen writers, equal-size archives and reusable native acoustic predictions."""

import json
import os
import sys

import pandas
import torch
from forms import NOUN, OUT, ROOT, polarity, script

sys.path.insert(0, str((ROOT / "opus_dialog").resolve()))
from evaluate import VoxText, bf, classify, old, prepares, save_json, save_rows, sign


def answers(x, feat, queries):
    output = {}
    for start in range(0, len(queries), 4):
        batch = queries[start : start + 4]
        texts = [q + old.run.SUFFIX[o] for q in batch for o in (0, 1)]
        logits = x.read([feat] * len(texts), texts).tolist()
        assert all(abs(v) < float("inf") for row in logits for v in row)
        for j, q in enumerate(batch):
            output[q] = [
                int((b > a) == bool(o))
                for o, (a, b) in enumerate(logits[2 * j : 2 * j + 2])
            ]
    return output


@torch.inference_mode()
def main(name):
    old.configure()
    files = [
        OUT / f
        for f in (
            "manifest.json",
            "stems.json",
            "sources.json",
            "streams.json",
            "protocol.txt",
            "forms.py",
            "score.py",
        )
    ]
    files.extend([ROOT / "route_replication/policy.py", ROOT / "split_store/router.py"])
    identity = {str(p): old.filehash(p) for p in files}
    clips = json.loads((OUT / "manifest.json").read_text())
    stems = json.loads((OUT / "stems.json").read_text())
    metadata = json.loads((OUT / "streams.json").read_text())
    x = old.get_model(name)
    states = old.frozen(name, x)
    text = VoxText(x) if name == "voxtral" else x
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    routes, acoustic, heads = {}, [], []
    for c in clips:
        cid, source = c["id"], c["writer"]
        assert old.filehash(old.Path(c["path"])) == c["sha256"]
        qs = sorted(
            {
                turn[2][0]
                for target in NOUN
                if target != c["wlabel"]
                for turn in script(c, target, stems)
            }
        )
        for q in qs:
            if (source, q) not in routes:
                sem, logits = classify(text, source, q, old.run.SUFFIX)
                routes[source, q] = dict(
                    source=source,
                    query=q,
                    semantic=sem,
                    polarity=polarity(q, sem),
                    logits=logits,
                )
        data = {}
        for tag in ("pure", "split"):
            blob = (old.CACHE / "streams" / f"{cid}-{tag}.ogg").read_bytes()
            assert old.sha(blob) == metadata[cid][tag]["sha256"] and len(blob) <= 24576
            data[tag] = blob
        payload = source.encode() + b"\0" + data["split"]
        prompts = [source + old.run.SUFFIX[o] for o in (0, 1)]
        for seed, (state, axis, _) in states.items():
            x.w.load_state_dict(state)
            z = x.write(c["path"], [source])[0]
            value = z.flatten().dot(axis["axis"]) - axis["threshold"]
            logits = x.read([z, z], prompts)
            direct = (logits[0, 0] - logits[0, 1] + (logits[1, 1] - logits[1, 0])) * 0.5
            for arm, margin in (("axis", value), ("direct", direct)):
                assert torch.isfinite(margin)
                packet = bf(margin) + payload
                assert len(packet) <= 24576
                heads.append(
                    dict(
                        id=cid,
                        seed=seed,
                        arm=arm,
                        yes=int(sign(packet)),
                        header=packet[:2].hex(),
                        sha256=old.sha(packet),
                    )
                )
        pcm = {}
        for tag, blob in data.items():
            h = metadata[cid][tag]["pcm"]
            if h not in pcm:
                feat = old.get_features(x, name, blob)
                pcm[h] = answers(x, feat, qs)
        for q in qs:
            pure = pcm[metadata[cid]["pure"]["pcm"]][q]
            split = pcm[metadata[cid]["split"]["pcm"]][q]
            acoustic.append(
                dict(
                    id=cid,
                    query=q,
                    pure0=pure[0],
                    pure1=pure[1],
                    split0=split[0],
                    split1=split[1],
                )
            )
        prepares(x)
    save_rows(folder / "headers.csv", heads)
    save_rows(folder / "acoustic.csv", acoustic)
    save_json(folder / "routes.json", list(routes.values()))
    identity.update(
        {
            str(p): old.filehash(p)
            for p in [
                folder / f for f in ("routes.json", "headers.csv", "acoustic.csv")
            ]
        }
    )
    save_json(
        folder / "audit.json",
        dict(
            hashes=identity,
            weights={
                s: [v[2]["source"], v[2]["axis_sha256"]] for s, v in states.items()
            },
            gpu=os.environ["CUDA_VISIBLE_DEVICES"],
        ),
    )
    print(
        name,
        "complete",
        len(clips),
        "videos",
        len(routes),
        "question pairs",
        flush=True,
    )


if __name__ == "__main__":
    main(sys.argv[1])
