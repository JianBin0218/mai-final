"""Local, pinned integrations for the two composite checkpoints."""

import json
from functools import lru_cache
from types import SimpleNamespace
from unittest.mock import patch
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoFeatureExtractor
from baseline import waveform


def load(name, folder, opts):
    if name == "salmonn":
        return salmonn(folder)
    if name == "ultravox":
        return ultravox(folder, opts)
    raise ValueError(name)


def salmonn(folder):
    sys.path.insert(0, str(folder.resolve()))
    from model import SALMONN

    base = folder.parent / "salmonn_components"
    net = SALMONN(
        ckpt=folder / "salmonn_7b_v0.pth",
        whisper_path=base / "whisper",
        beats_path=next((base / "beats_path").glob("*.pt")),
        vicuna_path=base / "vicuna",
    )
    net.cuda().eval()
    tok = net.llama_tokenizer
    llm = net.llama_model
    embed = llm.get_input_embeddings()

    def encode(s, bos=False):
        ids = tok(s, add_special_tokens=False).input_ids
        if bos:
            ids = [tok.bos_token_id] + ids
        return embed(torch.tensor([ids], device="cuda"))

    left = encode("USER: <Speech>", True)

    def tail(q):
        return encode("</Speech> " + q + "\nASSISTANT:")

    @lru_cache(256)
    def audio(path):
        captured = {}

        def intercept(**kw):
            captured["emb"] = kw["inputs_embeds"]
            return torch.tensor([[tok.eos_token_id]], device="cuda")

        with (
            patch.object(llm, "generate", intercept),
            torch.autocast("cuda", dtype=torch.float16),
        ):
            net.generate(str(path), prompt="")
        emb = captured["emb"]
        right = tail("")
        assert torch.equal(emb[:, : left.shape[1]], left) and torch.equal(
            emb[:, -right.shape[1] :], right
        )
        return emb[:, left.shape[1] : -right.shape[1]].to(torch.float16)

    def score(path, q, ids):
        seq = (
            torch.cat((left, audio(path), tail(q)), dim=1)
            if path
            else encode("USER: " + q + "\nASSISTANT:", True)
        )
        out = llm(inputs_embeds=seq, use_cache=False).logits[0, -1, ids].float()
        assert torch.isfinite(out).all()
        return out.tolist()

    return (
        SimpleNamespace(
            tokenizer=tok, audio=audio, left=left, tail=tail, encode=encode
        ),
        net,
        score,
    )


def ultravox(folder, opts):
    from accelerate import init_empty_weights
    from safetensors.torch import load_file

    sys.path.insert(0, str(folder.parent.resolve()))
    from ultravox.ultravox_config import UltravoxConfig
    from ultravox.ultravox_model import UltravoxModel
    from ultravox.ultravox_processing import UltravoxProcessor

    base = folder.parent / "llama"
    raw = json.loads((folder / "config.json").read_text())
    raw["text_model_id"] = str(base.resolve())
    cfg = UltravoxConfig(**raw)
    cfg.text_model_id = None  # The complete pinned Llama is attached below.
    # The published checkpoint omits frozen Llama weights. Materialize its
    # audio/projector tensors by exact key and load the official Llama separately.
    with init_empty_weights():
        model = UltravoxModel(cfg)
    state = load_file(str(folder / "model.safetensors"))
    info = model.load_state_dict(state, strict=False, assign=True)
    assert not info.unexpected_keys and all(
        k.startswith("language_model.") for k in info.missing_keys
    ), info
    assert not any(k.startswith("language_model.") for k in state), (
        "partial override needs explicit merging"
    )
    model.language_model = AutoModelForCausalLM.from_pretrained(base, **opts)
    assert not [n for n, p in model.named_parameters() if p.is_meta]
    model.to(device="cuda", dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(folder)
    tok.padding_side = "left"
    tok.pad_token = tok.eos_token
    proc = UltravoxProcessor(
        audio_processor=AutoFeatureExtractor.from_pretrained(
            folder.parent / "whisper_turbo_processor"
        ),
        tokenizer=tok,
        stack_factor=cfg.stack_factor,
    )

    def score(path, q, ids):
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": ("<|audio|>\n" if path else "") + q}],
            add_generation_prompt=True,
            tokenize=False,
        )
        ins = proc(
            text=prompt,
            audio=waveform(path) if path else None,
            sampling_rate=16000,
            return_tensors="pt",
        )
        ins = {
            k: v.to(
                device="cuda", dtype=model.dtype if v.is_floating_point() else v.dtype
            )
            for k, v in ins.items()
        }
        out = model(**ins, use_cache=False).logits[0, -1, ids].float()
        assert torch.isfinite(out).all()
        return out.tolist()

    return proc, model, score
