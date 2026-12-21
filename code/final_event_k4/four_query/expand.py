"""Additional historical ESC parents for the same 48 original training templates."""
from collections import defaultdict, Counter
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import numpy as np
import soundfile as sf

K = Path("final_event_k4")
A = K / "reuse"
D = K / "coupling"
HERE = K / "four_query"
OUT = HERE / "build/expanded"
OLD = Path(os.environ.get("MAI_LEGACY_DIR","/tmp2/b12902071/m_final"))
FOLDERS = [
    "work_ab_writer_20261124_1/runs/b-writer-event-probe-v1/stimuli/sources",
    "work_ab_writer_20261124_1/runs/b-writer-pairs-replication-v1/stimuli/sources",
    "work_ab_writer_20261124_1/runs/b-writer-pairs-v1/stimuli/sources",
    "work_ab_20261124_1/runs/a-response-v2/stimuli/sources",
    "transfer_dev_1202/confirm/sources", "data", "final_pair_pilot/sources"
]
RATE = 44100
SLOT = 5*RATE
GAP = RATE//4
SEED = 2026121517
REPEATS = 6


def read(path):
    return json.loads(path.read_bytes())


def digest(b):
    return hashlib.sha256(b).hexdigest()


def get_paths():
    # Explicit ESC50_AUDIO_DIR is exclusive, including on a host with old caches.
    direct = os.getenv("ESC50_AUDIO_DIR")
    dirs = [Path(direct)] if direct else [OLD / folder for folder in FOLDERS]
    if not direct and os.getenv("EXTRA_ESC_DIR"):
        dirs.append(Path(os.environ["EXTRA_ESC_DIR"]))
    return {p.name:p for folder in dirs for p in folder.glob("[1-5]-[0-9]*-[A-Z]-*.wav")}


def eligible():
    files = get_paths()
    csvfile = Path(os.environ.get("ESC50_METADATA",OLD / "data/esc50.csv"))
    excl = read(D / "exclusions.json")
    assert digest(csvfile.read_bytes()) == excl["esc_metadata"]
    clips = {r["filename"]:r for r in csv.DictReader(csvfile.read_text().splitlines())}
    tree = read(Path(os.environ.get("ESC50_TREE",K / "cache/coupling/esc-tree.json")))
    assert tree["sha"] == "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6" and not tree["truncated"]
    blobs = {Path(o["path"]).name:o["sha"] for o in tree["tree"] if o["path"].endswith(".wav")}
    assert len(blobs) == len(clips) == 2000
    names = {q["category"] for c in read(D/"training.json") for q in c["questions"]}
    exclude = set(sum([excl[n] for n in ("urban", "clotho", "prior_fsd")], []))
    exclude.update(r["src_file"] for gs in read(K/"groups.json").values() for g in gs for r in g)
    for collection in [read(D/"sources.json"),read(A/"sources.json"),read(A/"reserve.json")["parts"]]:
        exclude.update(r["id"] for gs in collection.values() for g in gs for r in g)
    inventory = {}
    for f in sorted(set(files) & set(clips)):
        info = clips[f]
        parent = info["src_file"]
        if parent in exclude or info["category"] not in names or parent in inventory:
            continue
        inventory[parent] = dict(name=f, parent=parent, blob=blobs[f], category=info["category"])
    return list(inventory.values())


def plan():
    rows = eligible()
    by_name = defaultdict(list)
    for r in rows:
        by_name[r["category"]].append(r)
    assert len(by_name) == 49
    available = defaultdict(list)
    groups = []
    rng = random.Random(SEED)
    train = read(D / "training.json")
    for repeat in range(REPEATS):
        for j in range(48):
            q = train[j*4]["questions"]
            assert len({r["category"] for r in q}) == 4
            sources = []
            for r in q:
                key = r["category"]
                if not available[key]:
                    available[key] = list(by_name[key])
                    rng.shuffle(available[key])
                sources.append(available[key].pop())
            assert len({r["parent"] for r in sources}) == 4
            groups.append(dict(template=j, repeat=repeat, sources=sources))
    used = Counter(r["parent"] for g in groups for r in g["sources"])
    return dict(seed=SEED, templates=48, repeats=REPEATS, eligible=len(rows),
                distinct=len(used), max_uses=max(used.values()), groups=groups)


def audio(entry, paths):
    blob = paths[entry["name"]].read_bytes()
    assert hashlib.sha1(b"blob " + str(len(blob)).encode() + b"\0" + blob).hexdigest() == entry["blob"], entry
    x, rate = sf.read(io.BytesIO(blob), dtype="float64")
    assert rate == RATE and x.shape == (SLOT,) and np.isfinite(x).all()
    power = np.sqrt(np.mean(x*x))
    assert power > 0
    return x / power


def shorten(x, rng):
    # Retain the highest-energy interval of a random duration, without a label or question.
    n = rng.randint(round(.30*RATE), SLOT)
    c = np.r_[0.,np.cumsum(x*x)]
    start = int(np.argmax(c[n:] - c[:-n]))
    a = x[start:start+n].copy()
    fade = np.sin(np.linspace(0,np.pi/2,441))**2
    a[:441] *= fade
    a[-441:] *= fade[::-1]
    x = np.zeros(SLOT, np.float64)
    mid = (SLOT-n)//2
    x[mid:mid+n] = a
    assert np.isfinite(x).all() and np.linalg.norm(x)>0
    return x / np.sqrt(np.mean(x*x)), [start,n]


def render(data, root=OUT, varied=False):
    paths = get_paths()
    files = []
    rng = random.Random(2026121519)
    for i, group in enumerate(data["groups"]):
        waves = [audio(s, paths) for s in group["sources"]]
        if varied:
            waves, intervals = zip(*(shorten(x,rng) for x in waves))
        gain = .94 / (max(abs(x).max() for x in waves[:2]) + max(abs(x).max() for x in waves[2:]))
        for a in (0, 1):
            for b in (2, 3):
                x = np.zeros(SLOT*2+GAP, np.float64)
                x[:SLOT], x[-SLOT:] = gain*waves[a], gain*waves[b]
                y = np.rint(32767*x).astype("<i2")
                path = root / f"{i:03d}-{a}{b}.wav"
                if not path.exists():
                    sf.write(path, y, RATE, subtype="PCM_16")
                val, rate = sf.read(path, dtype="int16")
                assert np.array_equal(val, y) and rate == RATE
                files.append(dict(name=path.name, wave=digest(path.read_bytes()), template=group["template"],
                                  index=group["template"]*4+2*a+b-2))
                if varied:
                    files[-1].update(intervals=[intervals[a],intervals[b]])
        if (i+1) % 48 == 0:
            print(i+1,"groups",flush=True)
    assert len(files) == 4 * len(data["groups"])
    return files


def smoke(design):
    """Verify 32 regenerated WAV files against both frozen encoder manifests."""
    sample = dict(groups=design["groups"][:4])
    paths = get_paths()
    needed = sorted({s["name"] for g in sample["groups"] for s in g["sources"]})
    if not set(needed) <= set(paths):
        raise SystemExit("Point ESC50_AUDIO_DIR at the original files. Missing " +
                         ", ".join(sorted(set(needed)-set(paths))))
    with tempfile.TemporaryDirectory() as tmp:
        for corpus in ("wider","varied"):
            root = Path(tmp)/corpus
            root.mkdir()
            waves = render(sample,root,corpus=="varied")
            assert len(waves)==16
            for m in ("qwen","dasheng"):
                inputs = read(HERE/f"evidence/review/{m}-encoder.json")["files"]
                assert [v["wave"] for v in waves]==inputs[corpus+"-0000"]["waves"][:16]
            print(corpus,"16 mixture hashes match both manifests")


if __name__ == "__main__":
    assert os.sched_getaffinity(0) <= set(range(4)) and __debug__
    spec = OUT / "sources.json"
    frozen = HERE / "training_sources.json"
    assert digest(frozen.read_bytes()) == "5cff1f060583d7443b41c3b8ff4d5f8e1b8cfa327b6d5e397ed387f433289aa1"
    design = read(frozen)
    assert len(design["groups"])==48*REPEATS
    if "--sample-files" in sys.argv:
        print("\n".join(sorted({s["name"] for g in design["groups"][:4] for s in g["sources"]})))
        raise SystemExit(0)
    if "--smoke" in sys.argv:
        smoke(design)
        raise SystemExit(0)
    OUT.mkdir(exist_ok=True, parents=True)
    if spec.exists():
        assert read(spec) == design
    if "--audit-inventory" in sys.argv:
        assert plan() == design
    print({k:v for k,v in design.items() if k!="groups"},flush=True)
    if not spec.exists():
        spec.write_text(json.dumps(design,sort_keys=True,indent=2)+"\n")
    if "--varied" in sys.argv:
        root = OUT.parent/"varied"
        root.mkdir(exist_ok=True)
        waves = render(design, root, True)
        (root/"waves.json").write_text(json.dumps(waves,sort_keys=True,indent=2)+"\n")
        assert digest((root/"waves.json").read_bytes()) == "897a38c19d2f89f610d8a8d4873e547704bcbcd17338a176f185d35bb4f7e411"
        print("varied", len(waves), "distinct", len({x["wave"] for x in waves}),
              digest((root/"waves.json").read_bytes()), flush=True)
    if "--render" in sys.argv:
        waves = render(design)
        (OUT / "waves.json").write_text(json.dumps(waves,sort_keys=True,indent=2)+"\n")
        assert digest((OUT/"waves.json").read_bytes()) == "8988e100c6a498ebb1c5cb3b2d3788abd7a465f34c3153b6ea2a506c124c1015"
        print("rendered", len(waves), "distinct", len({x["wave"] for x in waves}), flush=True)
