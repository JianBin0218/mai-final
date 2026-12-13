"""Cut the frozen pairs and independently verify all frame labels and waveform identities."""
import csv
import hashlib
import io
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from scipy.signal import resample_poly
import soundfile as sf

from select_pairs import C, D
from source import fetch, seal
from verify_annotations import REPO, REV

CACHE = D.parent.parent / "cache/evidence_scope/order"


def materialize(pair, metadata):
    parent = pair["parent"]
    metadata_path = metadata[parent]
    response = requests.get(f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{metadata_path}", timeout=60)
    response.raise_for_status()
    labels = list(csv.reader(io.StringIO(response.text)))
    with (C / "labels" / (parent + ".csv")).open() as stream:
        assert labels == list(csv.reader(stream)), parent
    frame_class = np.array([r[:2] for r in labels], dtype=int)
    wav = fetch(pair["audio_path"], CACHE / "parents" / (parent + ".wav"), pair["source_sha256"])
    result = []
    with sf.SoundFile(wav) as track:
        assert track.channels == 4
        for clip in pair["clips"]:
            start = clip["start"]
            first = start * 10
            rows = frame_class[(frame_class[:, 0] >= first) & (frame_class[:, 0] < first + 120)]
            onsets = []
            for event in pair["classes"]:
                frames = np.unique(rows[rows[:, 1] == event, 0]) - first
                assert len(frames) >= 5
                onsets.append(int(frames[0]))
            assert onsets[:2] == clip["onsets_100ms"]
            assert (onsets[0] < onsets[1]) == clip["a_before_b"]
            track.seek(start * track.samplerate)
            y = track.read(12 * track.samplerate, dtype="float32")[:, 0]
            assert len(y) == 12 * track.samplerate
            factor = math.gcd(16000, track.samplerate)
            audio = resample_poly(y, 16000 // factor, track.samplerate // factor)
            assert len(audio) == 12 * 16000 and np.isfinite(audio).all()
            name = f"{parent}-{start:03d}"
            path = CACHE / "audio" / (name + ".wav")
            stage = path.with_suffix(".part")
            sf.write(stage, audio, 16000, format="WAV", subtype="PCM_16")
            stage.replace(path)
            result.append(dict(id=name, path=str(path), wav_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                               start=start, a_before_b=clip["a_before_b"], onsets=onsets))
    return dict(parent=parent, room=pair["room"], classes=pair["classes"], terms=pair["terms"],
                source_sha256=pair["source_sha256"], annotation=metadata_path,
                annotation_sha256=hashlib.sha256(response.content).hexdigest(), clips=result)


def main():
    for sub in ("parents", "audio"):
        (CACHE / sub).mkdir(parents=True, exist_ok=True)
    response = requests.get(f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}", timeout=30)
    response.raise_for_status()
    paths = {Path(x["rfilename"]).stem: x["rfilename"] for x in response.json()["siblings"]
             if "metadata_dev.zip.contents" in x["rfilename"] and x["rfilename"].endswith(".csv")}
    pairs = json.loads((D / "pairs.json").read_text())
    with ThreadPoolExecutor(3) as pool:
        result = list(pool.map(lambda pair: materialize(pair, paths), pairs))
    assert all(len({r["a_before_b"] for r in p["clips"]}) == 2 for p in result)
    seal(D / "clips.json", dict(annotation_repository=REPO, annotation_revision=REV, pairs=result))
    print("Verified matched order reversals from", len(result), "distinct recordings", flush=True)


if __name__ == "__main__":
    main()
