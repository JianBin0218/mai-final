"""Materialize the pinned Microsoft snapshot on the research volume."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import requests

REV = "93f923e1a7727d1c4f446756212d9d3e8fcc5d81"
BASE = "https://huggingface.co/microsoft/Phi-4-multimodal-instruct"
DEST = Path("final_event_k4/cache/phi4mm")


def fetch(entry, dest=DEST, base=BASE, rev=REV, headers=None):
    name = entry["rfilename"]
    path = dest / name
    path.parent.mkdir(parents=True, exist_ok=True)

    def new_hash():
        if entry.get("lfs"):
            return hashlib.sha256()
        return hashlib.sha1(f"blob {entry['size']}\0".encode())

    expected = entry.get("lfs", {}).get("sha256") or entry["blobId"]
    if path.exists() and path.stat().st_size == entry["size"]:
        h = new_hash()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 << 20), b""):
                h.update(chunk)
        if h.hexdigest() == expected:
            return
    tmp = path.with_suffix(path.suffix + ".partial")
    for attempt in range(4):
        try:
            h = new_hash()
            with requests.get(
                f"{base}/resolve/{rev}/{name}", headers=headers, stream=True, timeout=(20, 120)
            ) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(4 << 20):
                        f.write(chunk)
                        h.update(chunk)
            assert tmp.stat().st_size == entry["size"]
            assert h.hexdigest() == expected
            tmp.replace(path)
            print(name, path.stat().st_size, flush=True)
            return
        except (requests.RequestException, AssertionError):
            if attempt == 3:
                raise


def snapshot(base, rev, dest, suffixes):
    r = requests.get(
        f"https://huggingface.co/api/models/{base.removeprefix('https://huggingface.co/')}/revision/{rev}?blobs=true",
        timeout=30,
    )
    r.raise_for_status()
    entries = [
        e
        for e in r.json()["siblings"]
        if "/" not in e["rfilename"]
        and e["rfilename"].endswith(suffixes)
    ]
    entries.sort(key=lambda e: e["size"])
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda entry: fetch(entry, dest, base, rev), entries))


if __name__ == "__main__":
    snapshot(BASE, REV, DEST, (".json", ".py", ".txt", ".safetensors"))
