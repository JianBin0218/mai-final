"""Evaluate fixed text, acoustic and K=4 readouts once, then replay deterministic policies."""
import json
import os
import sys
from pathlib import Path

import pandas
import torch
from policy import additional, guarded

ROOT = Path("final_event_k4")
OUT = ROOT / "route_replication"
sys.path.insert(0, str((ROOT / "opus_dialog").resolve()))
from evaluate import VoxText, bf, classify, native, old, prepares, save_json, save_rows, sign
from questions import NOUN, turns


@torch.inference_mode()
def main(name):
    old.configure()
    clips = json.loads((OUT / "manifest.json").read_text())
    streams = json.loads((OUT / "streams.json").read_text())
    x = old.get_model(name)
    states = old.frozen(name, x)
    text = VoxText(x) if name == "voxtral" else x
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    routes = {}
    rows, headers = [], []
    for c in clips:
        cid, source = c["id"], c["writer"]
        assert old.filehash(Path(c["path"])) == c["sha256"]
        data = {}
        for arm in ("pure", "split"):
            data[arm] = (old.CACHE / "streams" / f"{cid}-{arm}.ogg").read_bytes()
            assert old.sha(data[arm]) == streams[cid][arm]["sha256"] and len(data[arm]) <= 24576
        qs = [source + old.run.SUFFIX[o] for o in (0, 1)]
        for seed, (state, axis, _) in states.items():
            x.w.load_state_dict(state)
            z = x.write(c["path"], [source])[0]
            val = z.flatten().dot(axis["axis"]) - axis["threshold"]
            logits = x.read([z, z], qs)
            direct = ((logits[0, 0] - logits[0, 1]) + (logits[1, 1] - logits[1, 0])) / 2
            assert torch.isfinite(val) and torch.isfinite(direct)
            payload = source.encode() + b"\0" + data["split"]
            for arm, margin in (("direct", direct), ("axis", val)):
                packet = bf(margin) + payload
                assert len(packet) <= 24576
                headers.append(dict(id=cid, seed=seed, arm=arm, header=packet[:2].hex(),
                                    yes=int(sign(packet)), packet_sha256=old.sha(packet)))
        features = {}
        for arm, payload in data.items():
            pcm_hash = streams[cid][arm]["pcm"]
            if pcm_hash not in features:
                features[pcm_hash] = old.get_features(x, name, payload)
        for kind, query, gold, field, invert in turns(c) + additional(c, NOUN):
            key = source, query
            if key not in routes:
                branch, logits = classify(text, source, query, old.run.SUFFIX)
                routes[key] = dict(source=source, query=query, semantic=branch,
                                   guarded=guarded(source, query, logits), logits=logits)
            answers = {pcm: native(x, feat, query) for pcm, feat in features.items()}
            row = dict(id=cid, group=c["group"], kind=kind, query=query, source=source,
                       gold=gold, truth=int(c[field]) ^ invert)
            for arm in data:
                row[arm+"0"], row[arm+"1"] = answers[streams[cid][arm]["pcm"]]
            rows.append(row)
        prepares(x)
    save_rows(folder / "acoustic.csv", rows)
    save_rows(folder / "headers.csv", headers)
    save_json(folder / "routes.json", list(routes.values()))
    dependencies = [OUT / f for f in ("manifest.json", "streams.json", "protocol.txt", "policy.py", "score.py")]
    dependencies += [ROOT / "opus_dialog/questions.py", ROOT / "split_store/router.py"]
    dependencies += [folder / f for f in ("acoustic.csv", "headers.csv", "routes.json")]
    save_json(folder / "audit.json", dict(hashes={str(p):old.filehash(p) for p in dependencies},
              weights={s:[v[2]["source"],v[2]["axis_sha256"]] for s,v in states.items()},
              physical_gpu=os.environ["CUDA_VISIBLE_DEVICES"]))
    print(name, len(clips), "verified", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
