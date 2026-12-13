"""Apply the original ESC event gate using the official Voxtral instruct interface."""

import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import torch
from transformers import VoxtralForConditionalGeneration, VoxtralProcessor

from fetch import REV

BASE = Path("final_event_k4")
DEV = BASE / "third_model"
OUT = BASE / "voxtral"
MODEL = BASE / "cache/voxtral"
sys.path.insert(0, str(DEV.resolve()))
from gate import gate_statistics


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(17)
    files = json.loads((OUT / "files.json").read_text())
    assert files["revision"] == REV
    for f in files["files"]:
        p = MODEL / f["name"]
        assert p.stat().st_size == f["size"]
        if f["sha256"]:
            assert digest(p) == f["sha256"]
        else:
            content = p.read_bytes()
            assert (
                hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
                == f["git_blob"]
            )
    proc = VoxtralProcessor.from_pretrained(MODEL, local_files_only=True)
    model = (
        VoxtralForConditionalGeneration.from_pretrained(
            MODEL,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": 0},
        )
        .eval()
        .requires_grad_(False)
    )
    ids = [proc.tokenizer.encode(letter, add_special_tokens=False) for letter in "AB"]
    assert all(len(v) == 1 for v in ids) and ids[0] != ids[1]
    ids = [v[0] for v in ids]
    root = BASE / "cache/dev"
    for p, h in json.loads((DEV / "dev_waveforms.json").read_text()).items():
        assert digest(root / p) == h

    def native(path, prompt):
        content = [{"type": "audio", "path": str(path)}] if path is not None else []
        content.append({"type": "text", "text": prompt})
        ins = proc.apply_chat_template([{"role": "user", "content": content}]).to(
            model.device, model.dtype
        )
        scores = (
            model(**ins, use_cache=False, logits_to_keep=1).logits[0, -1, ids].float()
        )
        assert torch.isfinite(scores).all()
        return scores.tolist()

    text = lru_cache(None)(lambda q: native(None, q))
    scores = []
    for i, r in enumerate(json.loads((DEV / "pairs.json").read_text())):
        if r["task"] != "event":
            continue
        a, b = r["options"]
        q = f"{r['question']}\nA. {a}\nB. {b}\nAnswer with only A or B."
        for j, path in enumerate(r["clips"]):
            for mode, (v, t) in (("full", native(root / path, q)), ("text", text(q))):
                scores.append(
                    dict(
                        group=r["group"], pair=i, path=path, mode=mode, gold=j, A=v, B=t
                    )
                )
    with (OUT / "dev_scores.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=scores[0])
        w.writeheader()
        w.writerows(scores)
    result = gate_statistics(OUT, DEV / "pairs.json")
    (OUT / "audit.json").write_text(
        json.dumps(
            dict(
                revision=REV,
                ids=ids,
                files=digest(OUT / "files.json"),
                pairs=digest(DEV / "pairs.json"),
                development_waveforms=digest(DEV / "dev_waveforms.json"),
                result=digest(OUT / "dev_result.json"),
            ),
            indent=2,
        )
        + "\n"
    )
    print(result, flush=True)


if __name__ == "__main__":
    main()
