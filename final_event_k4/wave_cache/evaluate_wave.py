"""Time first follow-up and resident-feature reads using the frozen native model."""

import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from prepare_codec import (
    BASE,
    OUT,
    STORE,
    cohort,
    digest,
    validate_blob,
    decoded_reference,
)

sys.path.insert(0, str(STORE.resolve()))
from codec import decode

sys.path.insert(0, str((BASE / "repair").resolve()))
from experiment import configure, load_model, run
from relation import save


def elapsed(function):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = function()
    torch.cuda.synchronize()
    return result, (time.perf_counter() - start) * 1000


@torch.no_grad()
def main(name):
    configure()
    model, _, _ = load_model(name)
    if name == "qwen":
        model.m.cache_dir = None
    params = torch.load(
        STORE / name / "basis.pt", map_location=model.device, weights_only=True
    )

    def features(blob):
        # BytesIO works with the same SoundFile-based preprocessing as real study paths.
        return type(model).audio.__wrapped__(model, io.BytesIO(blob))

    def score(seq, prompts):
        return model.read([seq, seq], prompts)

    def opus(blob, prompts):
        seq = features(blob)
        return seq, score(seq, prompts)

    def packed(record, prompts):
        return score(decode(record.to(model.device), params), prompts)

    for k in range(2):
        buf = io.BytesIO()
        t = np.arange(16000 * (k + 1)) / 16000
        sf.write(
            buf,
            (0.1 * np.sin(2 * np.pi * 300 * t)).astype("float32"),
            16000,
            format="OGG",
            subtype="OPUS",
        )
        prompts = ["Can you hear a sound?" + run.SUFFIX[o] for o in (0, 1)]
        opus(buf.getvalue(), prompts)
        packed(torch.zeros(4, len(params["center"]), dtype=torch.bfloat16), prompts)
    for group in ("fresh", "broad"):
        split, root = cohort(group)
        folder = OUT / group / name
        records = torch.load(root / name / "17/records.pt", weights_only=True)
        streams = json.loads((folder / "streams.json").read_text())
        clips = {c["id"]: c for c in split["test"]}
        assert set(clips) == set(records) == {r["id"] for r in streams["items"]}
        pcm = decoded_reference(group, name)
        out = []
        for idx, item in enumerate(streams["items"]):
            cid = item["id"]
            c = clips[cid]
            record = records[cid]
            path = folder / (cid + ".opusbin")

            data = path.read_bytes()
            validate_blob(
                data,
                item,
                record.flatten()[:1].view(torch.uint8).numpy().tobytes(),
                pcm,
            )
            assert item["budget"] == record.numel() * 2
            blob = data[2:]
            prompts = [c["followup"] + run.SUFFIX[o] for o in (0, 1)]
            # Populate the text/template cache equally before either timed path.
            for prompt in prompts:
                model.template(prompt)
            if idx % 2 == 0:
                (seq, v), om = elapsed(lambda: opus(blob, prompts))
                p, pm = elapsed(lambda: packed(record, prompts))
            else:
                p, pm = elapsed(lambda: packed(record, prompts))
                (seq, v), om = elapsed(lambda: opus(blob, prompts))
            again, hot = elapsed(lambda: score(seq, prompts))
            assert (
                torch.equal(v, again)
                and torch.isfinite(v).all()
                and torch.isfinite(p).all()
            )
            for arm, values, ms, n, size in [
                ("opus", v, om, len(seq), len(data)),
                ("packed", p, pm, 64, record.numel() * 2),
                ("resident", again, hot, len(seq), seq.numel() * seq.element_size()),
            ]:
                for o, (a, b) in enumerate(values.tolist()):
                    out.append(
                        dict(
                            id=cid,
                            group=c["group"],
                            old=c["old"],
                            new=c["new"],
                            arm=arm,
                            layout=o,
                            A=a,
                            B=b,
                            ms=ms,
                            positions=n,
                            bytes=size,
                        )
                    )
        save(out, folder / "scores.csv")
        (folder / "audit.json").write_text(
            json.dumps(
                dict(
                    scores=digest(folder / "scores.csv"),
                    streams=digest(folder / "streams.json"),
                    basis=digest(STORE / name / "basis.pt"),
                    protocol=digest(OUT / "protocol.txt"),
                    device=torch.cuda.get_device_name(0),
                    torch_version=str(torch.__version__),
                ),
                indent=2,
            )
            + "\n"
        )
        print(group, name, len(out), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
