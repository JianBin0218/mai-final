"""Reconstruct frozen experimental audio from pinned public sources. Run from repo root."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from query_transfer.urban.prepare_urban import render

ROOT = Path("final_event_k4")
Q = ROOT / "query_transfer"
U = Q / "urban"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get(path, url, expected, local):
    if not path.exists():
        tmp = path.with_suffix(".part")
        path.parent.mkdir(exist_ok=True, parents=True)
        if local and (local / path.name).is_file():
            shutil.copyfile(local / path.name, tmp)
        else:
            with urlopen(url, timeout=120) as src, tmp.open("wb") as dest:
                shutil.copyfileobj(src, dest, length=1 << 20)
        if digest(tmp) != expected:
            raise ValueError(f"source checksum mismatch for {path}")
        tmp.replace(path)
    if digest(path) != expected:
        raise ValueError(f"source checksum mismatch for {path}")


def esc(local):
    base = json.loads((ROOT / "audit.json").read_text())["revision"]
    groups = json.loads((ROOT / "groups.json").read_text())
    (ROOT / "clips").mkdir(exist_ok=True)
    for split, rows in json.loads((ROOT / "clips.json").read_text()).items():
        for clip in rows:
            waves = []
            for j in clip["slots"]:
                row = groups[split][clip["group"]][j]
                name = row["filename"]
                dest = ROOT / "sources" / name
                get(dest, f"{base}/audio/{name}", row["sha256"], local)
                wave, sr = sf.read(dest, dtype="float32")
                assert sr == 44100 and wave.shape == (220500,)
                waves.append(wave * (0.9 / np.abs(wave).max()))
            wave = np.concatenate(
                (waves[0], np.zeros(11025, dtype="float32"), waves[1])
            )
            sf.write(clip["path"], wave, 44100, subtype="PCM_16")


def desed(local):
    meta = json.loads((Q / "provenance.json").read_text())
    want = dict(meta["recording_hashes"])
    base = meta["recordings"]["upstream"].replace("/tree/", "/resolve/")
    dest = Q / "audio"
    dest.mkdir(exist_ok=True)
    for name, h in meta["recordings"]["files"].items():
        path = ROOT / "cache" / "desed" / name
        get(path, f"{base}/data/{name}", h, local)
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=4, columns=["file", "audio"], use_threads=False
        ):
            for row in batch.to_pylist():
                f = Path(row["file"]).stem + ".wav"
                if f in want:
                    assert hashlib.sha256(
                        row["audio"]["bytes"]
                    ).hexdigest() == want.pop(f)
                    (dest / f).write_bytes(row["audio"]["bytes"])
    assert not want


def urban(local, root=U, levels=(0, 6)):
    groups = json.loads((root / "sources.json").read_text())
    from query_transfer.urban.prepare_urban import AUDIO

    for group in groups:
        for row in group:
            name = row["slice_file_name"]
            get(
                root / "sources" / name,
                f"{AUDIO}/fold{row['fold']}/{name}",
                row["sha256"],
                local,
            )
    assert render(groups, root=root, levels=levels) == json.loads(
        (root / "manifest.json").read_text()
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("domain", choices=["esc", "desed", "urban", "replication", "all"])
    p.add_argument(
        "--local-sources",
        type=Path,
        help="Directory of original WAVs or DESED parquet shards, by basename.",
    )
    a = p.parse_args()
    for domain, func in (
        ("esc", esc),
        ("desed", desed),
        ("urban", urban),
        ("replication", lambda local: urban(local, Q / "replication", (0,))),
    ):
        if a.domain in ("all", domain):
            func(a.local_sources)
            print(f"Restored {domain}.")
    checks = json.loads((ROOT / "waveform_sha256.json").read_text())
    for d, files in checks.items():
        if a.domain in ("all", d):
            for name, h in files.items():
                if digest(Path(name)) != h:
                    raise ValueError(f"rendered waveform mismatch for {name}")
            print(f"Verified {len(files)} {d} waveform hashes.")


if __name__ == "__main__":
    main()
