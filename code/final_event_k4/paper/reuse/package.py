"""Collect the frozen inputs required by reuse/new_run.py.

Historical report builders are available in the prior study commit. The
preflight depends only on the evidence and the two recorded training plans.
"""
import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
K = Path("final_event_k4")
A = K / "reuse"
D = K / "coupling"
MODELS = ("qwen", "dasheng")


def files(preflight):
    if not preflight or Path.cwd() != ROOT:
        raise ValueError("Run the input-only preflight from code/")
    sys.path.insert(0, str(D.resolve()))
    try:
        from prepare_run import inputs
    finally:
        sys.path.pop(0)

    paths = set(inputs(with_fits=True))
    paths.update(p for p in D.glob("*.md") if p.name != "LEARNING.md")
    paths.update(D.glob("*.json"))
    paths.update((D/"results.csv", D/"events.jsonl"))
    for model in MODELS:
        folder = D/model
        paths.update(folder.glob("*.json"))
        paths.update(folder.glob("*.csv"))
        paths.add(folder/"precision.npz")
        for split, count in (("test", 80), ("domestic", 32)):
            index = folder/split/"complete.json"
            members = json.loads(index.read_bytes())["files"]
            assert len(members) == count
            paths.add(index)
            paths.update(index.parent/name for name in members)

    for lock, field in (("lock.json", "prepared"), ("family_lock.json", "files")):
        for name, expected in json.loads((A/lock).read_bytes())[field].items():
            path = Path(name)
            assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, path
            paths.add(path)
            if path.name == "axis.pt":
                paths.add(path.with_name("audit.json"))
    paths.update(K/name for name in (
        "confirm/stats.py", "evidence_scope/after_job.py", "waveform_sha256.json", "clips.json"))
    paths.update(Path("phase2/a-final-v1")/name for name in ("manifest.json", "LICENSE-Clotho-AQA.txt"))
    paths.update(p for p in A.iterdir() if p.is_file() and p.name != "events.jsonl" and
                 p.suffix in {".py", ".json", ".md", ".csv", ".npz", ".sh", ".sha256", ".jsonl", ".gz", ".txt"})
    paths.update(p for p in Path(__file__).resolve().parent.relative_to(ROOT).glob("*.py"))
    for model in MODELS:
        paths.update(A/model/name for name in (
            "frame_pca.json", "frame_pca.npz", "pilot_dev.json", "development.json")
            if (A/model/name).is_file())
        for stage in ("pilot", "development"):
            paths.update(p for p in (A/model/stage).iterdir() if p.suffix in {".gz", ".json"})

    for p in paths:
        assert p.is_file() and not p.is_absolute() and ".." not in p.parts and "build" not in p.parts, p
        assert p.suffix not in {".wav", ".ogg", ".mp3", ".flac", ".safetensors", ".log", ".bin"}
        assert p.stat().st_size < 64 * 2**20
    return {str(p): p.read_bytes() for p in sorted(paths)}
