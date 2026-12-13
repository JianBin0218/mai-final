"""Build and byte-verify source-disjoint natural event quartets from the FSD50K evaluation set."""

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import soundfile as sf

ROOT = Path("final_event_k4")
OUT = ROOT / "confirm"
CACHE = ROOT / "cache/confirm"
REV = "ccf1acaff12f3f4a4c10052dddafbb6d22152c9b"
REPO = "Fhrozen/FSD50k"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/"
WRITERS = {
    "Bark": "dog",
    "Meow": "cat",
    "Breathing": "breathing",
    "Clapping": "clapping",
    "Church_bell": "church_bells",
    "Cough": "coughing",
    "Footsteps": "footsteps",
    "Walk_and_footsteps": "footsteps",
    "Sneeze": "sneezing",
    "Fireworks": "fireworks",
    "Siren": "siren",
    "Thunder": "thunderstorm",
    "Laughter": "laughing",
    "Crow": "crow",
    "Toilet_flush": "toilet_flush",
    "Engine": "engine",
    "Cricket": "crickets",
    "Rain": "rain",
    "Wind": "wind",
    "Vehicle_horn_and_car_horn_and_honking": "car_horn",
}
TARGETS = {
    "Speech": "someone speaking",
    "Music": "music",
    "Cheering": "people cheering",
    "Doorbell": "a doorbell",
    "Guitar": "a guitar",
    "Piano": "a piano",
    "Drum": "a drum",
    "Singing": "someone singing",
    "Bicycle": "a bicycle",
    "Chatter": "people chattering",
    "Keys_jangling": "keys jangling",
    "Sliding_door": "a sliding door",
    "Frying_(food)": "food frying",
    "Dishes_and_pots_and_pans": "dishes or pots and pans",
    "Hammer": "hammering",
    "Drill": "a drill",
    "Camera": "a camera",
    "Screaming": "someone screaming",
    "Chewing_and_mastication": "someone chewing",
    "Scissors": "scissors",
    "Applause": "applause",
    "Bus": "a bus",
    "Boat_and_Water_vehicle": "a boat",
    "Motorcycle": "a motorcycle",
    "Whispering": "someone whispering",
    "Bicycle_bell": "a bicycle bell",
    "Conversation": "a conversation",
    "Run": "someone running",
    "Zipper_(clothing)": "a zipper",
}
# Clapping and applause denote substantially the same event. Exclude applause as a novel target.
TARGETS.pop("Applause")
WRITERS.pop("Footsteps")  # Official FSD50K name is Walk_and_footsteps.


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def metadata():
    CACHE.mkdir(exist_ok=True, parents=True)
    paths = ["labels/eval.csv", "metadata/eval_clips_info_FSD50K.json"]
    for f in paths:
        p = CACHE / Path(f).name
        r = requests.get(BASE + f, timeout=50)
        r.raise_for_status()
        if p.exists():
            assert p.read_bytes() == r.content
        else:
            p.write_bytes(r.content)
    items = []
    url = f"https://huggingface.co/api/datasets/{REPO}/tree/{REV}/clips/eval?limit=1000"
    while url:
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        items.extend(r.json())
        url = r.links.get("next", {}).get("url")
    return {Path(v["path"]).stem: v for v in items}


def get_audio(c):
    p = Path(c["path"])
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists() or digest(p) != c["sha256"]:
        tmp = p.with_suffix(".part")
        for attempt in range(3):
            try:
                with requests.get(
                    BASE + f"clips/eval/{c['id']}.wav", stream=True, timeout=(15, 60)
                ) as r:
                    r.raise_for_status()
                    with tmp.open("wb") as f:
                        for chunk in r.iter_content(1 << 18):
                            f.write(chunk)
                assert digest(tmp) == c["sha256"]
                tmp.replace(p)
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
    assert digest(p) == c["sha256"]
    info = sf.info(p)
    assert info.channels == 1 and info.samplerate == 44100
    assert 1.2 <= info.duration <= 25.1


def main(output=OUT, seed=20261211, previous=()):
    files = metadata()
    train = json.loads((ROOT / "clips.json").read_text())["train"]
    questions = {q["category"]: q["stem"] for c in train for q in c["questions"]}
    bans = set(
        json.loads((ROOT / "query_transfer/urban/excluded_parents.json").read_text())
    )
    for sub in ("urban", "replication"):
        bans.update(
            str(s["fsID"])
            for g in json.loads(
                (ROOT / f"query_transfer/{sub}/sources.json").read_text()
            )
            for s in g
        )
    users = json.loads((CACHE / "eval_clips_info_FSD50K.json").read_text())
    bans.update(str(c["id"]) for c in previous)
    excluded_uploaders = {c["uploader"] for c in previous}
    rng = random.Random(seed)
    audio = {}
    for r in csv.DictReader((CACHE / "eval.csv").open()):
        i = r["fname"]
        if i in bans or not users[i]["uploader"] or users[i]["uploader"] in excluded_uploaders:
            continue
        v = files[i]
        duration = (v["size"] - 44) / 88200
        if 1.3 <= duration <= 24.9:
            audio[i] = (set(r["labels"].split(",")), users[i]["uploader"], duration)
    # Shared label pools are immutable. Select one anchor from the both-present cell and
    # find negatives close in duration, without reusing any contributor.
    eligible = defaultdict(list)
    for i, (labs, _, __) in sorted(audio.items()):
        for w in sorted(labs & WRITERS.keys()):
            for t in sorted(labs & TARGETS.keys()):
                eligible[w, t].append(i)
    for v in eligible.values():
        rng.shuffle(v)
    used = set()
    counts = Counter()
    wcounts = Counter()
    prior = Counter()
    groups = []
    for group in range(48):
        options = sorted(
            eligible,
            key=lambda k: (counts[k[1]], wcounts[k[0]], prior[k], rng.random()),
        )
        batch = None
        for w, t in options:
            # Avoid pairings for which one sound label necessarily entails the other.
            if (w, t) in {
                ("Engine", "Motorcycle"),
                ("Engine", "Bus"),
                ("Engine", "Boat_and_Water_vehicle"),
                ("Breathing", "Run"),
            }:
                continue
            for anchor in eligible[w, t]:
                _, u, sec = audio[anchor]
                if u in used:
                    continue
                chosen = {(1, 1): anchor}
                local = used | {u}
                for bits in ((1, 0), (0, 1), (0, 0)):
                    opts = [
                        i
                        for i, (ls, user, duration) in audio.items()
                        if user not in local
                        and sec / 1.41 <= duration <= sec * 1.41
                        and (int(w in ls), int(t in ls)) == bits
                    ]
                    if not opts:
                        break
                    i = rng.choice(sorted(opts))
                    chosen[bits] = i
                    local.add(audio[i][1])
                if len(chosen) == 4:
                    batch = chosen
                    break
            if batch:
                break
        if not batch:
            break
        counts[t] += 1
        wcounts[w] += 1
        prior[w, t] += 1
        g = []
        for (a, b), i in sorted(batch.items()):
            used.add(audio[i][1])
            v = files[i]
            g.append(
                dict(
                    group=group,
                    id=i,
                    uploader=audio[i][1],
                    path=str(CACHE / "audio" / f"{i}.wav"),
                    sha256=v["lfs"]["oid"],
                    writer=questions[WRITERS[w]],
                    followup=f"Can you hear {TARGETS[t]}?",
                    wlabel=w,
                    tlabel=t,
                    old=a,
                    new=b,
                )
            )
        groups.append(g)
    assert len(groups) >= 32, len(groups)
    rng.shuffle(groups)
    cut = len(groups) // 4
    result = {k: sum(v, []) for k, v in [("dev", groups[:cut]), ("test", groups[cut:])]}
    rows = result["dev"] + result["test"]
    assert len(used) == len(rows) and len({r["id"] for r in rows}) == len(rows)
    assert not bans.intersection(r["id"] for r in rows)
    assert not {r["followup"] for r in rows}.intersection(questions.values())
    assert not excluded_uploaders.intersection(used)
    dest = output / "manifest.json"
    body = json.dumps(result, indent=2) + "\n"
    if dest.exists():
        assert dest.read_text() == body
    else:
        dest.write_text(body)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(get_audio, rows))
    print(
        "Verified",
        len(rows),
        "recordings and uploaders,",
        len(groups),
        "quartets, labels",
        dict(counts),
        flush=True,
    )


if __name__ == "__main__":
    main()
