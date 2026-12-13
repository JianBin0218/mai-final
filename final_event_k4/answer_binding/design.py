"""Matched, within-waveform question swaps. No model imports here."""
import hashlib
import json
from pathlib import Path

K = Path("final_event_k4")
D = K / "answer_binding"
U = K / "query_transfer/urban"
MODELS = ("qwen", "dasheng")
SEEDS = (17, 23, 41)
PLAN = "70b6543be5254be17ba6b10bb19ba57024104fc0b5e24bb9f3c21fe499a03e13"
PHRASE = dict(car_horn="a car horn", dog_bark="a dog barking", engine_idling="an engine running",
              siren="a siren", air_conditioner="an air conditioner", children_playing="children playing",
              drilling="a drill", gun_shot="a gunshot", jackhammer="a jackhammer", street_music="street music")


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, data):
    tmp = p.with_suffix(".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(p)


def inventory():
    assert sha(D / "PROTOCOL.md") == PLAN
    waves = read(K / "waveform_sha256.json")
    items = []
    for c in read(K / "clips.json")["test"]:
        qs = c["questions"]
        assert [q["idx"] for q in qs] == list(range(4))
        bits = [int(q["yes"]) for q in qs]
        assert [i for i, x in enumerate(bits) if x] == c["slots"]
        items.append(dict(domain="ESC", group=c["group"], path=c["path"], fold=0, bits=bits,
                          stems=[q["stem"] for q in qs], wave=waves["esc"][c["path"]]))
    groups = read(U / "sources.json")
    for c in read(U / "manifest.json"):
        if c["db"] != 0:
            continue
        group = groups[c["group"]]
        assert [x["slot"] for x in group] == list(range(4))
        stems = ["Can you hear " + PHRASE[x["class"]] + "?" for x in group]
        assert stems[::2] == c["stems"]
        bits = [x for bit in c["bits"] for x in (bit, 1-bit)]
        assert Path(c["path"]).name.endswith(f"-{bits[1]}{2+bits[3]}-0dB.wav")
        items.append(dict(domain="Urban", group=c["group"], path=c["path"], fold=c["fold"],
                          bits=bits, stems=stems, wave=waves["urban"][c["path"]]))
    assert len({c["path"] for c in items}) == len(items) == 288
    for c in items:
        assert len(set(c["stems"])) == 4 and all(s.startswith("Can you hear ") and s.endswith("?") for s in c["stems"])
        assert all(c["bits"][i] != c["bits"][i^1] for i in range(4))
    return items


def prompts(c):
    stems = c["stems"]
    names = [s[len("Can you hear "):-1] for s in stems]
    writers = dict(canonical=stems)
    for word in ("present", "absent"):
        writers[word] = [f"Is the following sound {word} in this recording: {n}?" for n in names]
    readers = {}
    for task, questions in writers.items():
        for t, question in enumerate(questions):
            for layout, (a,b) in enumerate([("yes","no"), ("no","yes")]):
                readers[f"{task}/{t}/{layout}"] = question + f"\nA. {a}\nB. {b}\nAnswer with only A or B."
    for t in (0, 2):
        for o in (0, 1):
            a,b = names[t+o],names[t+1-o]
            readers[f"identity/{t}/{o}"] = f"Which of these sounds can you hear in the recording?\nA. {a}\nB. {b}\nAnswer with only A or B."
    return writers, readers


def wanted(key, w):
    task, target, _ = key.split("/")
    return task == "canonical" or int(target)//2 != w//2


def files(m, seed):
    src = K / "third_model" / str(seed) if m == "dasheng" else (K if seed == 17 else K / f"seed-{seed}")
    axis = K / "decision_axis" / m / str(seed)
    root = K / ("third_model/readout" if m == "dasheng" else "query_transfer/single_clip") / str(seed)
    data = read(axis / "audit.json")
    assert sha(axis / "axis.pt") == data["axis_sha256"] and data["seed"] == seed
    assert sha(src / "question.pt") == data["source"]
    return src / "question.pt", axis / "axis.pt", root / "decoder.npz"


def setup():
    items = inventory()
    entry = dict(protocol=PLAN, clips=items, prompts={c["path"]: prompts(c) for c in items},
                 scripts={f: sha(D / f) for f in ("design.py", "score.py")},
                 inputs={str(f): sha(f) for m in MODELS for s in SEEDS for f in files(m,s)})
    path = D / "design.json"
    if not path.exists():
        save(path, entry)
    assert json.loads(json.dumps(entry)) == read(path)
    return sha(path)

