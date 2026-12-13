import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import soundfile as sf
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path("final_event_k4")
OUT = ROOT / "opus_confirm"
CACHE = ROOT / "cache/opus_confirm"
sys.path.insert(0, str((ROOT / "confirm").resolve()))
from prepare import BASE, REPO, REV, TARGETS, WRITERS


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def session():
    s = requests.Session()
    s.mount(
        "https://",
        HTTPAdapter(
            max_retries=Retry(
                total=4, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504]
            )
        ),
    )
    return s


def metadata():
    cache = CACHE / "tree.json"
    http = session()
    for path in ("labels/dev.csv", "metadata/dev_clips_info_FSD50K.json"):
        p = CACHE / Path(path).name
        if not p.exists():
            r = http.get(BASE + path, timeout=80)
            r.raise_for_status()
            p.write_bytes(r.content)
    if not cache.exists():
        items = {}
        url = f"https://huggingface.co/api/datasets/{REPO}/tree/{REV}/clips/dev?limit=1000"
        while url:
            r = http.get(url, timeout=80)
            r.raise_for_status()
            for v in r.json():
                items[Path(v["path"]).stem] = [v["size"], v["lfs"]["oid"]]
            url = r.links.get("next", {}).get("url")
        cache.write_text(json.dumps(items))
    return json.loads(cache.read_text())


def select(
    *,
    output=OUT,
    extra_prior=(),
    vocabulary=None,
    seed=20261219,
    allow_exhaustion=False,
):
    tree = metadata()
    rows = list(csv.DictReader((CACHE / "dev.csv").open()))
    meta = json.loads((CACHE / "dev_clips_info_FSD50K.json").read_text())
    bans = set(
        json.loads((ROOT / "query_transfer/urban/excluded_parents.json").read_text())
    )
    bans.update(
        r["fsID"]
        for r in csv.DictReader((ROOT / "query_transfer/urban/metadata.csv").open())
    )
    bans.update(p.name.split("-")[1] for p in (ROOT / "sources").glob("*-*-*-*.wav"))
    old = []
    for study in ("confirm", "read_length", "split_store"):
        split = json.loads((ROOT / study / "manifest.json").read_text())
        old.extend(split["dev"] + split["test"])
    old.extend(extra_prior)
    bans.update(r["id"] for r in old)
    blocked = {r["uploader"] for r in old}
    # The pinned excluded_parents file includes all 1,524 ESC and 5,905 Clotho source IDs.
    train = json.loads((ROOT / "clips.json").read_text())["train"]
    stems = {q["category"]: q["stem"] for c in train for q in c["questions"]}
    audio = {}
    pools = defaultdict(list)
    for r in rows:
        i = r["fname"]
        u = meta[i]["uploader"]
        sec = (tree[i][0] - 44) / 88200
        if i in bans or not u or u in blocked or not 2.5 <= sec <= 18.0:
            continue
        labels = set(r["labels"].split(","))
        audio[i] = (labels, u, sec)
        for w in sorted(labels & WRITERS.keys()):
            for t in sorted(labels & TARGETS.keys()):
                if vocabulary is not None and not {w, t} <= vocabulary:
                    continue
                if (w, t) not in {
                    ("Engine", "Motorcycle"),
                    ("Engine", "Bus"),
                    ("Engine", "Boat_and_Water_vehicle"),
                    ("Breathing", "Run"),
                }:
                    pools[w, t].append(i)
    rng = random.Random(seed)
    for key in sorted(pools):
        pools[key].sort()
        rng.shuffle(pools[key])
    anchors = {audio[i][1] for pool in pools.values() for i in pool}
    used = set()
    out = []
    wc, tc, pc = Counter(), Counter(), Counter()
    for group in range(48):
        for w, t in sorted(
            sorted(pools), key=lambda k: (tc[k[1]], wc[k[0]], pc[k], rng.random())
        ):
            for anchor in pools[w, t]:
                _, u, sec = audio[anchor]
                if u in used:
                    continue
                batch = {(1, 1): anchor}
                local = used | {u}
                for a, b in [(1, 0), (0, 1), (0, 0)]:
                    possible = [
                        i
                        for i, (ls, user, d) in audio.items()
                        if user not in local
                        and sec / 1.41 <= d <= sec * 1.41
                        and (w in ls, t in ls) == (a, b)
                    ]
                    if not possible:
                        break
                    preferred = [i for i in possible if audio[i][1] not in anchors]
                    i = rng.choice(sorted(preferred or possible))
                    batch[a, b] = i
                    local.add(audio[i][1])
                if len(batch) == 4:
                    break
            else:
                continue
            if len(batch) == 4:
                break
        else:
            if allow_exhaustion and out:
                break
            raise ValueError(
                f"Insufficient disjoint quartets at {group}, {len(audio)} eligible clips, {len(pools)} event pairs, {len({audio[i][1] for pool in pools.values() for i in pool})} anchor uploaders"
            )
        used = local
        wc[w] += 1
        tc[t] += 1
        pc[w, t] += 1
        for (a, b), i in sorted(batch.items()):
            out.append(
                {
                    "id": i,
                    "group": group,
                    "uploader": audio[i][1],
                    "old": a,
                    "new": b,
                    "wlabel": w,
                    "tlabel": t,
                    "writer": stems[WRITERS[w]],
                    "followup": f"Can you hear {TARGETS[t]}?",
                    "sha256": tree[i][1],
                    "path": str(CACHE / "audio" / (i + ".wav")),
                }
            )
    assert len({c["sha256"] for c in out}) == len(used) == len(out)
    assert len(out) == 192 or (allow_exhaustion and len(out) % 4 == 0)
    assert used.isdisjoint(blocked) and bans.isdisjoint(c["id"] for c in out)
    assert {c["sha256"] for c in out}.isdisjoint(c["sha256"] for c in old)
    p = output / "manifest.json"
    body = json.dumps(out, indent=2) + "\n"
    if p.exists():
        assert p.read_text() == body
    else:
        p.write_text(body)
    (output / "selection.json").write_text(
        json.dumps(
            {
                "revision": REV,
                "protocol": digest(output / "protocol.txt"),
                "manifest": digest(p),
                "prior_fsd_uploaders": len(blocked),
                "excluded_source_ids": len(bans),
                "old_events": wc,
                "new_events": tc,
            },
            indent=2,
        )
        + "\n"
    )
    return out


def download(c):
    p = Path(c["path"])
    if not p.exists() or digest(p) != c["sha256"]:
        r = session().get(BASE + "clips/dev/" + c["id"] + ".wav", timeout=70)
        r.raise_for_status()
        tmp = p.with_suffix(".part")
        tmp.write_bytes(r.content)
        assert digest(tmp) == c["sha256"]
        tmp.replace(p)
    info = sf.info(p)
    assert (
        info.channels == 1 and info.samplerate == 44100 and 2.49 < info.duration < 18.01
    )


if __name__ == "__main__":
    (CACHE / "audio").mkdir(parents=True, exist_ok=True)
    records = select()
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(download, records))
    print(len(records), "verified")
