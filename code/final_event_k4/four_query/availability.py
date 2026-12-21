"""Check parent and uploader separation without opening or scoring any candidate audio."""
from collections import Counter
from pathlib import Path
import hashlib
import re
import json
import sys

K = Path("final_event_k4")
A = K/"reuse"
HERE = K/"four_query"
sys.path.insert(0,str(A.resolve()))
from inventory import REQUIRED, VISIBLE
from allocate import choose
from sources import read, rows, save, sha, digest, D, FBASE

SEED = 2026121529


def pool():
    old = read(A/"exclusions.json")
    banned = set(old["parent_ids"])
    prev_users = set(old["uploader_hashes"])
    f0, f1 = K/"cache/opus_confirm", K/"cache/confirm"
    for name in [f0/"dev.csv",f1/"eval.csv",f0/"dev_clips_info_FSD50K.json",f1/"eval_clips_info_FSD50K.json",
                 f0/"tree.json",f1/"eval_files.json",D/"training.json",D/"sources.json",D/"exclusions.json"]:
        assert sha(name) == old["inputs"][str(name)]
    users = {**read(f0/"dev_clips_info_FSD50K.json"),**read(f1/"eval_clips_info_FSD50K.json")}
    tree = {"dev":read(f0/"tree.json"),
            "eval":{Path(r["path"]).stem:[r["size"],r["lfs"]["oid"]] for r in read(f1/"eval_files.json")}}
    # All ESC parents (including the historical training extension) and their known FSD uploaders.
    esc = set(read(D/"exclusions.json")["all_esc"])
    assert esc <= banned
    used = {digest(users[i]["uploader"].casefold().encode()) for i in esc&users.keys() if users[i]["uploader"]}
    used.update(r["uploader_hash"] for g in read(D/"sources.json")["FSD"] for r in g)
    for groups in [read(A/"sources.json"),read(A/"reserve.json")["parts"]]:
        for series in groups.values():
            for group in series:
                for item in group:
                    used.add(item["uploader_hash"])
                    banned.add(item["id"])
    for path in ("crowd.json","field.json","reply_inputs.json"):
        for item in read(A/path)["recordings"]:
            used.add(item["author"])
            banned.update(re.findall(r"/sounds/([0-9]+)", item["source"]))
    names = {q["category"]:q["stem"] for c in read(D/"training.json") for q in c["questions"]}
    candidates = []
    for folder,part in ((f0,"dev"), (f1,"eval")):
        for row in rows(folder/(part+".csv")):
            key = row["fname"]
            if key in banned or not users[key]["uploader"]:
                continue
            uid = digest(users[key]["uploader"].casefold().encode())
            if uid in used:
                continue
            size, h = tree[part][key]
            if not .3 <= (size-44)/88200 <= 5.:
                continue
            tags = set(row["labels"].split(","))
            selected = set(VISIBLE) & tags
            if len(selected) != 1:
                continue
            label = selected.pop()
            if label in REQUIRED and REQUIRED[label] not in tags:
                continue
            target = VISIBLE[label]
            candidates.append(dict(id=key, name=f"fsd-{key}.wav", target=target, stem=names[target],
                               source_label=label, partition=part, sha256=h, bytes=size, uploader_hash=uid,
                               license=users[key]["license"], url=f"{FBASE}/{part}/{key}.wav",
                               strict=uid not in prev_users, tags=sorted(tags)))
    return candidates, set(map(tuple,old["training_pairs"]))


def allocate(candidates, bad):
    strict = [v for v in candidates if v["strict"]]
    for offset in range(64):
        first = choose(strict, bad, set(), 12, SEED+offset)
        if first is not None:
            break
    if first is None:
        raise ValueError("Not enough quartets with completely new uploaders")
    used = {v["uploader_hash"] for g in first for v in g}
    for j in range(64):
        rest = choose(candidates,bad,used,68,SEED+1000+j)
        if rest is not None:
            break
    if rest is None:
        raise ValueError("Not enough remaining uploaders")
    groups = first + rest
    assert len({v["id"] for g in groups for v in g}) == len({v["uploader_hash"] for g in groups for v in g}) == 320
    assert all(len({v["target"] for v in g})==4 for g in groups)
    assert all(tuple(sorted((a["target"],b["target"]))) not in bad for g in groups for a in g[:2] for b in g[2:])
    return dict(strict_seed=SEED+offset, other_seed=SEED+1000+j, groups=groups)


def describe(items):
    return dict(parents=len(items), uploaders=len({x["uploader_hash"] for x in items}),
                labels=len({x["target"] for x in items}), counts=Counter(x["target"] for x in items))


if __name__ == "__main__":
    candidates, bad = pool()
    strict = [r for r in candidates if r["strict"]]
    for label,subset in (("strict",strict), ("all",candidates)):
        print(label,describe(subset),flush=True)
    result = allocate(candidates, bad)
    selected = [v for g in result["groups"] for v in g]
    print("selected",describe(selected))
    print("fully new uploaders",sum(v["strict"] for v in selected),
          "intact quartets",sum(all(v["strict"] for v in g) for g in result["groups"]))
    path = HERE/"build/proposed.json"
    save(path, result)
    print("proposal only", sha(path))
