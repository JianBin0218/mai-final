"""Greedy full-vocabulary generation from the same frozen reader and stored memories."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import GenerationConfig

from labels import DIRECT, NAMING
from measure import BASE, OUT, gate, fingerprints

sys.path.insert(0, str((BASE / "repair").resolve()))
from experiment import configure, load_model, run


def decode(model, tokenizer, eos, examples, limit):
    sequences = []
    for memory, prompt in examples:
        if memory is None:
            seq = model.template(prompt, False)
        else:
            head, tail = model.template(prompt)
            seq = torch.cat([head, memory.to(model.dtype), tail])
        sequences.append(seq)
    width = max(len(seq) for seq in sequences)
    batch = sequences[0].new_zeros(len(sequences), width, sequences[0].shape[1])
    mask = torch.zeros(batch.shape[:2], dtype=torch.long, device=batch.device)
    for i, seq in enumerate(sequences):
        batch[i, -len(seq):] = seq
        mask[i, -len(seq):] = 1
    config = GenerationConfig(do_sample=False, num_beams=1, eos_token_id=eos,
                              pad_token_id=tokenizer.pad_token_id, max_new_tokens=limit,
                              use_cache=True)
    ids = model.m.lm.generate(inputs_embeds=batch, attention_mask=mask, generation_config=config)
    assert ids.shape[0] == len(examples) and 0 < ids.shape[1] <= limit
    for seq in ids.tolist():
        end = next((i for i, t in enumerate(seq) if t in eos), None)
        assert end is not None or len(seq) == limit
        trimmed = seq if end is None else seq[:end + 1]
        yield dict(tokens=trimmed, text=tokenizer.decode(trimmed, skip_special_tokens=True),
                   ended=end is not None)


def memories(x, clips, params, include_baselines):
    table = {(c["old"], c["new"]): c for c in clips}
    assert len(table) == 4 and len({(c["writer"], c["followup"]) for c in clips}) == 1
    states = {k: x.write(c["path"], [c["writer"]])[0] for k, c in table.items()}
    for bits, c in table.items():
        z = states[bits]
        donor_key = (1 - c["old"], c["new"])
        donor = states[donor_key]
        delta = (donor - z).flatten()
        axis, sham = (params[k].to(z) for k in ("axis", "sham"))
        shift = delta.dot(axis)
        transfer = z + (shift * axis).reshape_as(z)
        control = z + (shift.abs() * torch.where(delta.dot(sham) >= 0, 1., -1.) * sham).reshape_as(z)
        arms = dict(original=z, donor=donor, transplant=transfer, sham=control)
        if include_baselines:
            full = x.audio(c["path"])
            arms.update(full=full, pool=F.adaptive_avg_pool1d(full.float().T[None], 4)[0].T.contiguous())
        yield c, arms, table[donor_key]["id"]


@torch.no_grad()
def main(name, stage):
    assert stage in ("dev", "test")
    seed = run.SEED
    dest = OUT / name
    dest.mkdir(exist_ok=True)
    formats = ["direct", "naming"]
    if stage == "test":
        decision = gate(name)
        assert decision == json.loads((dest / "gate.json").read_text())
        formats = [k for k in formats if decision[k]["passed"]]
        if not formats:
            return
    else:
        assert seed == 17
    configure()
    x, _, source = load_model(name)
    proc = x.proc if name == "dasheng" else x.m.proc
    native = x.base if name == "dasheng" else x.m.base
    eos = native.generation_config.eos_token_id
    if isinstance(eos, int):
        eos = [eos]
    payload = fingerprints(name, seed)
    assert payload["source"] == source
    params = torch.load(BASE / "decision_axis" / name / str(seed) / "axis.pt", weights_only=True)
    sets = json.loads((BASE / "confirm/manifest.json").read_text())
    groups = defaultdict(list)
    for c in sets[stage]:
        assert run.sha(Path(c["path"])) == c["sha256"]
        groups[c["group"]].append(c)
    rows = []
    for group, clips in groups.items():
        pack = ([(c, dict(full=x.audio(c["path"]), text=None), None) for c in clips]
                if stage == "dev" else list(memories(x, clips, params, seed == 17)))
        for fmt in formats:
            todo, meta = [], []
            for c, arms, donor in pack:
                prompt = NAMING if fmt == "naming" else c["followup"] + DIRECT
                for arm, z in arms.items():
                    todo.append((z, prompt))
                    meta.append(dict(id=c["id"], group=group, seed=seed, arm=arm, fmt=fmt,
                                     donor=donor, prompt=prompt, hash=run.tensor_id(z) if z is not None else None))
            # Group like-length readouts for efficient left-padded generation.
            for start in range(0, len(todo), 8):
                generated = decode(x, proc.tokenizer, eos, todo[start:start+8], 32 if fmt == "naming" else 8)
                rows.extend(dict(**item, **out) for item, out in zip(meta[start:start+8], generated, strict=True))
    key = "dev" if stage == "dev" else str(seed)
    destpath = dest / f"{key}.jsonl"
    tmp = destpath.with_suffix(".part")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.replace(destpath)
    (dest / f"{key}.audit.json").write_text(json.dumps(dict(**payload, scores=run.sha(destpath), eos=eos), indent=2)+"\n")
    if stage == "dev":
        (dest / "gate.json").write_text(json.dumps(gate(name), indent=2) + "\n")
    print(name, stage, seed, formats, len(rows), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
