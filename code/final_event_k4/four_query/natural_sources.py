"""Select unused Clotho-AQA recordings without reading any model response.

The earlier study reserved the entire validation list administratively. Here an item
on that list must still be absent from every actual usage inventory. Older recordings
can supply teacher examples, with distinct uploaders from development and evaluation.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
import zipfile

K = Path("final_event_k4")
A = K / "reuse"
D = K / "coupling"
HERE = K / "four_query"
CACHE = HERE / "build/natural"
OUT = HERE / "evidence/natural"
sys.path.insert(0, str(A.resolve()))
from field_data import source_csv, source_id, key, author, EXPECTED
from sources import digest, freeze, read, sha

SEED = "natural-four-20261219"
PEOPLE = ("crowd", "field", "reply_inputs")


def identity(name):
    return digest((SEED + "|" + name).encode())


def known_audio():
    # All of these checks use the decoded native-rate PCM representation.
    seen = set(read(A / "field_history.json")["pcm"])
    for source in PEOPLE:
        seen.update(x["pcm"] for x in read(A / (source + ".json"))["recordings"])
    seen.update(read(HERE / "training_pcm.json").values())
    for root in (HERE / "evidence", HERE / "evidence/transfer"):
        seen.update(x["pcm"] for g in read(root / "mixtures.json")["groups"] for x in g["sources"])
    assert len(seen) == 6620
    return seen


def exclusions(infos):
    old = read(A / "field_history.json")["old"]
    filenames = set().union(*(seq for k, seq in old.items() if k != "validation"))
    assert set(old["validation"]) == {key(r["file_name"]) for r in source_csv("val")}
    people = [x for name in PEOPLE for x in read(A / (name + ".json"))["recordings"]]
    filenames.update(key(r["file"]) for r in people)
    users = {x["author"] for x in people}
    banned = read(D / "exclusions.json")
    ids = set().union(*(banned[k] for k in ("prior_fsd", "prior_esc", "all_esc", "urban")))
    # The Clotho-wide exclusion list in the earlier work prevented accidental use in
    # synthetic mixtures. Check which recordings were actually used for this study.
    names = {}
    ref = read(A / "exclusions.json")
    for directory, split in (("opus_confirm", "dev"), ("confirm", "eval")):
        p = K / "cache" / directory / (split + "_clips_info_FSD50K.json")
        assert sha(p) == ref["inputs"][str(p)]
        names.update(read(p))
    users.update(author(names[i]["uploader"]) for i in set(banned["all_esc"]) & names.keys()
                 if names[i]["uploader"])
    development = read(D / "sources.json")["FSD"]
    users.update(r["uploader_hash"] for group in development for r in group)
    other = set()
    for groups in [development, *read(A / "sources.json").values(), *read(A / "reserve.json")["parts"].values(),
                   read(HERE / "evidence/parents.json")["groups"], read(HERE / "evidence/transfer/parents.json")["groups"]]:
        for group in groups:
            for r in group:
                ids.add(r["id"])
                other.add(r["uploader_hash"])
    older = set()
    for r in infos:
        if key(r["file_name"]) in filenames:
            if source_id(r):
                ids.add(source_id(r))
            if r["manufacturer"].strip():
                older.add(author(r["manufacturer"]))
    return filenames, ids, users, other, older


def candidates():
    infos = source_csv("metadata")
    raw = {r["file_name"]: r for r in infos}
    lookup = defaultdict(list)
    for r in infos:
        lookup[key(r["file_name"])].append(r)
    previous, ids, users, other, older = exclusions(infos)
    rows = []
    for split in ("train", "val"):
        votes = defaultdict(lambda: defaultdict(list))
        for r in source_csv(split):
            votes[r["file_name"]][r["QuestionText"].strip()].append(r["answer"].strip().casefold())
        for name, answers in votes.items():
            yn = [(q, v.count("yes")) for q, v in answers.items() if len(v) == 3 and set(v) <= {"yes", "no"}]
            if len(yn) != 4:
                continue
            if name in raw:
                meta = raw[name]
            else:
                meta, = lookup[key(name)]
            if not meta["manufacturer"].strip() or not source_id(meta):
                continue
            uploader = author(meta["manufacturer"])
            bits = [int(n >= 2) for _, n in yn]
            row = dict(file=name, member=meta["file_name"], split=split, source=meta["sound_link"],
                       license=meta["license"], author=uploader, id=source_id(meta),
                       stems=[q for q, _ in yn], yes=[n for _, n in yn], bits=bits,
                       named=key(name) in previous, known_id=source_id(meta) in ids,
                       blocked=uploader in users, fsd_author=uploader in other, older_author=uploader in older)
            rows.append(row)
    return sorted(rows, key=lambda r: identity(r["file"]))


def distinct(seq):
    chosen = {}
    for row in seq:
        chosen.setdefault(row["author"], row)
    out = list(chosen.values())
    assert len(out) == len({c["id"] for c in out}) == len({key(c["file"]) for c in out})
    return out[:len(out) // 2 * 2]


def select():
    rows = candidates()
    fresh = [r for r in rows if sum(r["bits"]) == 2 and not (r["named"] or r["known_id"] or r["blocked"])]
    eval_set = distinct(fresh)
    prohibited = {c["author"] for c in eval_set}
    # Fit only on the official training split. These data are never used as the new test.
    old = {key(c["file"]) for name in PEOPLE for c in read(A / (name + ".json"))["recordings"]}
    old_people = {c["author"] for name in ("field", "reply_inputs") for c in read(A / (name + ".json"))["recordings"]}
    support = [r for r in rows if r["split"] == "train" and key(r["file"]) not in old
               and r["author"] not in prohibited | old_people]
    first = distinct(support)
    print("eligible test files", len(fresh), "authors", len({x["author"] for x in fresh}))
    print("support", len(support), "authors", len(first))
    for code, data in (("test", eval_set), ("support", first)):
        print(code, len(data), Counter(x["split"] for x in data), "other FSD uploaders",
              sum(x["fsd_author"] for x in data), "older Clotho uploaders", sum(x["older_author"] for x in data))
        for i, r in enumerate(data):
            r["key"] = code[0] + f"{i:03}"
    return dict(seed=SEED, md5=EXPECTED, recordings=eval_set, support=first,
                history=sha(A / "field_history.json"), eligible=len(fresh),
                uploaders=len({x["author"] for x in fresh}))


def exchange(records):
    # Maximize the number of intact pairs of strict uploaders. Among these
    # matchings minimize total absolute duration mismatch. Within each stratum,
    # an optimal pairing is adjacent in sorted order after removing any singleton.
    def grouped(group):
        items = sorted(group, key=lambda c: (c["duration"], identity(c["file"])))
        def best(without):
            kept = [r for r in items if r is not without]
            pairs = list(zip(kept[::2], kept[1::2], strict=True))
            return (sum(abs(i["duration"]-j["duration"]) for i,j in pairs), pairs, without)
        return [best(one) for one in items] if len(items) % 2 else [best(None)]

    def cost(left, right):
        a, b = left[2], right[2]
        gap = 0. if a is None else abs(a["duration"] - b["duration"])
        return left[0]+right[0]+gap, gap

    assert len(records) % 2 == 0
    strata = [grouped([r for r in records if (r["fsd_author"] or r["older_author"]) == s])
              for s in (False, True)]
    first, second = min(((l,r) for l in strata[0] for r in strata[1]),key=lambda z: cost(*z))
    assigned = first[1] + second[1]
    if first[2] is not None:
        assigned.append((first[2], second[2]))
    pair = {}
    for first, second in assigned:
        for i, j in ((first, second), (second, first)):
            assert i["author"] != j["author"] and i["pcm"] != j["pcm"]
            pair[i["key"]] = j["key"]
    return pair


def materialize(plan):
    from crowd_data import pinned
    from render import fingerprint
    import soundfile as sf

    prior = known_audio()
    files = []
    with zipfile.ZipFile(pinned("audio_files.zip")) as archive:
        names = [s for s in archive.namelist() if s.endswith(".wav") and "__MACOSX" not in s]
        members = {Path(x).name: x for x in names}
        assert len(names) == len(members)
        jobs = []
        for r in plan["support"] + plan["recordings"]:
            name = r["file"] if r["file"] in members else r["member"]
            if name not in members:
                name, = [n for n in members if key(n) == key(r["file"])]
            assert key(name) == key(r["file"])
            jobs.append((archive.getinfo(members[name]).header_offset, name, r))
        dest = CACHE / "audio"
        dest.mkdir(exist_ok=True, parents=True)
        for j, (_, name, r) in enumerate(sorted(jobs)):
            payload = archive.read(members[name])
            p = dest / (r["key"] + ".wav")
            if p.is_file():
                assert sha(p) == digest(payload)
            else:
                tmp = p.with_suffix(".part")
                tmp.write_bytes(payload)
                tmp.replace(p)
            info = sf.info(p)
            assert 0 < info.duration < 31
            stamp = fingerprint(p)
            files.append(dict(key=r["key"], wave=digest(payload), pcm=stamp, duration=info.duration,
                              zip_name=name, rate=info.samplerate, frames=info.frames, path=str(p)))
            if (j + 1) % 100 == 0:
                print("checked", j + 1, flush=True)
    index = {x["key"]: x for x in files}
    counts = Counter(c["pcm"] for c in files)
    bad = [x["key"] for x in files if counts[x["pcm"]] > 1 or (x["key"].startswith("t") and x["pcm"] in prior)]
    if bad:
        raise ValueError(f"Duplicate waveform audit required for {bad}")
    swaps = {name: exchange([dict(r, **index[r["key"]]) for r in plan[name]])
             for name in ("support", "recordings")}
    return dict(selection=sha(OUT/"sources.json"), prior=len(prior), files=index, swaps=swaps)


def audit(plan, info):
    assert plan["history"] == sha(A / "field_history.json")
    assert plan["md5"] == EXPECTED and plan["seed"] == SEED
    assert (len(plan["recordings"]), len(plan["support"])) == (100, 472)
    assert info["selection"] == sha(OUT / "sources.json")
    prior = known_audio()
    assert len(prior) == info["prior"]
    old = read(A / "field_history.json")["old"]
    historical = set().union(*(seq for k, seq in old.items() if k != "validation"))
    human = [r for name in PEOPLE for r in read(A/(name+".json"))["recordings"]]
    historical.update(key(r["file"]) for r in human)
    forbidden = {r["author"] for r in human}
    all_rows = []
    for name in ("recordings", "support"):
        pairs = info["swaps"][name]
        assert all(r['key'] == info['files'][r['key']]['key'] for r in plan[name])
        records = [dict(r, **info["files"][r["key"]]) for r in plan[name]]
        assert pairs == exchange(records) and len(pairs) == len(records)
        for c in records:
            assert len(set(c["stems"])) == len(c["bits"]) == len(c["yes"]) == 4
            assert [int(v >= 2) for v in c["yes"]] == c["bits"]
            assert pairs[pairs[c["key"]]] == c["key"]
            assert c["duration"] == c["frames"] / c["rate"] and c["duration"] < 31
            if name == "recordings":
                assert c["pcm"] not in prior and key(c["file"]) not in historical
                assert c["author"] not in forbidden and sum(c["bits"]) == 2
                assert not (c["named"] or c["known_id"] or c["blocked"])
            else:
                assert c["split"] == "train"
        all_rows.extend(records)
    for field in ("key", "file", "author", "id", "pcm", "wave"):
        assert len(set(r[field] for r in all_rows)) == len(all_rows)
    dev = read(A / "field.json")["recordings"]
    assert len(dev)==80
    for field in ("author","pcm","wave"):
        assert not {r[field] for r in all_rows} & {r[field] for r in dev}
    assert not {key(r["file"]) for r in all_rows} & {key(r["file"]) for r in dev}
    strict = {r["key"] for r in plan["recordings"] if not r["fsd_author"] and not r["older_author"]}
    assert len(strict) == 49 and sum(info["swaps"]["recordings"][k] in strict for k in strict)==48
    for subset in ("support","recordings"):
        gaps = [abs(info["files"][k]["duration"]-info["files"][v]["duration"])
                for k,v in info["swaps"][subset].items()]
        assert max(gaps) < 1.281
    print("No waveform or author overlap between support, development and test.")
    print("No match to", len(prior), "previous PCM fingerprints on test.")
    print("Strict subset", sum(not x["fsd_author"] and not x["older_author"] for x in plan["recordings"]))


def support_only(plan, info):
    """Project only training questions and training file identifiers for distillation."""
    return dict(rows=[dict(key=r["key"],stems=r["stems"],path=info["files"][r["key"]]["path"],
                           wave=info["files"][r["key"]]["wave"],other=info["swaps"]["support"][r["key"]])
                      for r in plan["support"]])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("select", "extract", "check"))
    args = p.parse_args()
    if args.action == "select":
        OUT.mkdir(exist_ok=True, parents=True)
        freeze(OUT / "sources.json", select())
        print("Selected", sha(OUT / "sources.json"))
        return
    plan = read(OUT / "sources.json")
    if args.action == "extract":
        assert plan == select()
        freeze(OUT / "audio.json", materialize(plan))
    info = read(OUT / "audio.json")
    audit(plan,info)
    if args.action == "extract":
        freeze(OUT / "support.json",support_only(plan,info))
    assert read(OUT / "support.json") == support_only(plan,info)


if __name__ == "__main__":
    assert __debug__
    main()
