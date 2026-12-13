"""Fetch pinned panel checkpoints into workstation project storage."""

import json
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor
import requests
from huggingface_hub import get_token

BASE = Path("final_event_k4")
sys.path.insert(0, str((BASE / "cross_model").resolve()))
from fetch_phi import fetch

MODELS = {
    "whisper_turbo_processor": (
        "openai/whisper-large-v3-turbo",
        "41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
    ),
    "llama": (
        "meta-llama/Llama-3.2-1B-Instruct",
        "9213176726f574b556790deb65791e0c5aa438b6",
    ),
    "gemma3n": ("google/gemma-3n-E4B-it", "c1221e9c62e34a43ab7ffacd1be0ea71f126ef10"),
    "meralion": ("MERaLiON/MERaLiON-2-3B", "a03e40e9ae4f45fb3d575ed7f67bd9fd5304920d"),
    "granite": (
        "ibm-granite/granite-speech-3.3-2b",
        "4ac2f02f413c6169ae8c0ccc217115a366e552d7",
    ),
    "ultravox": (
        "fixie-ai/ultravox-v0_5-llama-3_2-1b",
        "d7427993fa22fc69eabe0ad09cc82ccfcbc5d33d",
    ),
    "salmonn": ("tsinghua-ee/SALMONN-7B", "ed583f2c565c1110b3bf5772ed42d6744f3cc443"),
    "salmonn_components": (
        "AudioLLMs/SALMONN_7B",
        "b0f7c8581ff96dac823fb8e02c7303b33665e409",
    ),
}


def snapshot(name):
    repo, rev = MODELS[name]
    base = "https://huggingface.co/" + repo
    response = requests.get(
        f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true",
        timeout=30,
    )
    response.raise_for_status()
    files = response.json()["siblings"]
    if name == "whisper_turbo_processor":
        files = [e for e in files if e["rfilename"] == "preprocessor_config.json"]
    elif name == "salmonn_components":
        files = [
            e
            for e in files
            if e["rfilename"].startswith(("beats_path/", "vicuna/", "whisper/"))
            and e["rfilename"]
            not in {
                "whisper/pytorch_model.bin",
                "whisper/flax_model.msgpack",
                "whisper/tf_model.h5",
            }
        ]
    else:
        files = [
            e
            for e in files
            if e["rfilename"].endswith(
                (
                    ".md",
                    ".py",
                    ".json",
                    ".bin",
                    ".pth",
                    ".model",
                    ".safetensors",
                    ".txt",
                    ".jinja",
                )
            )
            and ("/" not in e["rfilename"] or name == "salmonn")
        ]
    if name == "granite":
        idx = requests.get(
            f"{base}/resolve/{rev}/model.safetensors.index.json", timeout=30
        )
        idx.raise_for_status()
        shards = set(idx.json()["weight_map"].values())
        files = [
            e
            for e in files
            if not e["rfilename"].startswith("model-") or e["rfilename"] in shards
        ]
    dest = BASE / "cache/panel" / name
    manifest = BASE / "model_panel" / name
    manifest.mkdir(parents=True, exist_ok=True)
    (manifest / "files.json").write_text(
        json.dumps(dict(repo=repo, revision=rev, files=files), indent=2) + "\n"
    )
    token = get_token() if name in {"llama", "gemma3n"} else None
    headers = {"Authorization": "Bearer " + token} if token else None
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(
            pool.map(
                lambda entry: fetch(entry, dest, base, rev, headers=headers),
                sorted(files, key=lambda e: e["size"]),
            )
        )


if __name__ == "__main__":
    errors = []
    for name in sys.argv[1:]:
        try:
            snapshot(name)
        except Exception as exc:
            print(name, type(exc).__name__, str(exc).split("?")[0], flush=True)
            errors.append(name)
    sys.exit(bool(errors))
