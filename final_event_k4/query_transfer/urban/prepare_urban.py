import csv
import hashlib
import itertools
import json
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from math import gcd
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path("final_event_k4/query_transfer/urban")
AUDIO = "https://huggingface.co/datasets/MahiA/UrbanSound8K/resolve/1b8115722ecb83284854a1452b2d702c27ad5bcc/audios"
PHRASES = {
    "car_horn": "a car horn",
    "dog_bark": "a dog barking",
    "engine_idling": "an engine running",
    "siren": "a siren",
    "air_conditioner": "an air conditioner",
    "children_playing": "children playing",
    "drilling": "a drill",
    "gun_shot": "a gunshot",
    "jackhammer": "a jackhammer",
    "street_music": "street music",
}
SHARED = {"car_horn", "dog_bark", "engine_idling", "siren"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(row, root=ROOT):
    f = root / "sources" / row["slice_file_name"]
    if not f.exists():
        for attempt in range(4):
            try:
                with urlopen(f"{AUDIO}/fold{row['fold']}/{f.name}", timeout=30) as src:
                    data = src.read()
                temp = f.with_suffix(".part")
                temp.write_bytes(data)
                assert sf.info(temp).duration >= 3.45
                temp.replace(f)
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(1 + attempt)
    row["sha256"] = digest(f)
    x, rate = sf.read(f, dtype="float32", always_2d=True)
    k = gcd(rate, 16000)
    wave = resample_poly(x.mean(1), 16000 // k, rate // k)
    out = np.zeros(64000, dtype=np.float32)
    length = min(len(wave), len(out))
    out[:length] = wave[:length]
    rms = np.sqrt(np.mean(out * out))
    assert np.isfinite(rms) and rms > 1e-8
    return out / rms


def render(groups, root=ROOT, levels=(0, 6)):
    outputs = []
    (root / "sources").mkdir(exist_ok=True)
    (root / "clips").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for g, group in enumerate(groups):
            waves = list(pool.map(partial(fetch, root=root), group))
            names = [group[t]["class"] for t in (0, 2)]
            for a, b in itertools.product((0, 1), (2, 3)):
                for db in levels:
                    ratio = 10 ** (db / 20)
                    signal = waves[a] * (1 if g % 2 else ratio) + waves[b] * (
                        ratio if g % 2 else 1
                    )
                    signal = 0.9 * signal / np.abs(signal).max()
                    f = root / "clips" / f"g{g:02d}-{a}{b}-{db}dB.wav"
                    sf.write(f, signal, 16000, subtype="PCM_16")
                    outputs.append(
                        dict(
                            group=g,
                            fold=int(group[0]["fold"]),
                            db=db,
                            path=str(f),
                            bits=[int(a == 0), int(b == 2)],
                            names=names,
                            stems=[f"Can you hear {PHRASES[n]}?" for n in names],
                        )
                    )
            if g % 10 == 9:
                print("built", g + 1, flush=True)
    return outputs


def main():
    excluded = set(json.loads((ROOT / "excluded_parents.json").read_text()))
    rows = list(csv.DictReader((ROOT / "metadata.csv").open()))
    rows = [
        r
        for r in rows
        if r["fsID"] not in excluded
        and r["salience"] == "1"
        and float(r["end"]) - float(r["start"]) >= 3.5
    ]
    rng = random.Random(2026120901)
    rng.shuffle(rows)
    used = set()
    target_counts = Counter()
    all_counts = Counter()
    groups = []
    for fold in range(1, 11):
        for _ in range(4):
            group = []
            for slot in (0, 2, 1, 3):
                eligible = [
                    r
                    for r in rows
                    if int(r["fold"]) == fold
                    and r["fsID"] not in used
                    and r["class"] not in {v["class"] for v in group}
                    and (slot != 0 or r["class"] in SHARED)
                ]
                if not eligible:
                    raise RuntimeError(
                        f"insufficient eligible source parents at fold {fold}"
                    )
                r = min(
                    eligible,
                    key=lambda r: (
                        target_counts[r["class"]] if slot in (0, 2) else 0,
                        all_counts[r["class"]],
                    ),
                )
                group.append(dict(r, slot=slot))
                used.add(r["fsID"])
                all_counts[r["class"]] += 1
                if slot in (0, 2):
                    target_counts[r["class"]] += 1
            groups.append(sorted(group, key=lambda r: r["slot"]))
    assert len(used) == 160 and not used & excluded
    outputs = render(groups)
    for filename, obj in (
        ("manifest", outputs),
        ("sources", groups),
        ("excluded_parents", sorted(excluded)),
    ):
        (ROOT / f"{filename}.part").write_text(json.dumps(obj, indent=2))
        (ROOT / f"{filename}.part").replace(ROOT / f"{filename}.json")
    print(target_counts)


if __name__ == "__main__":
    main()
