"""Choose 80 further groups by metadata. No waveform or model response enters selection."""
from collections import Counter,defaultdict
from pathlib import Path
import argparse
import json
import random
import re
from availability import K,A,D,HERE,FBASE,VISIBLE
from inventory import HELD
from reserve import PROMPTS,FAMILIES
from allocate import MUSIC,VOICE
from sources import read,sha,rows,freeze,digest

TARGETS = {**HELD,**PROMPTS}
PROPOSAL = "068491e61caa0b733053d683808645d72e98fcd030fbdda5bc582fbcad0b31ca"
SEED = 2026121901
N = 80
OUT = HERE/"evidence"/"transfer"
PLAN = OUT/"parents.json"
EXTRA = [
    MUSIC|{"Bowed_string_instrument","Wind_instrument_and_woodwind_instrument"},
    VOICE|{"Shout","Cheering"},
    {"Fart","Burping_and_eructation"},
    {"Coin_(dropping)","Cutlery_and_silverware","Chink_and_clink"},
]


def family(name):
    group = {name}
    for _ in range(len(FAMILIES)+len(EXTRA)):
        before = len(group)
        for kind in FAMILIES+EXTRA:
            if group & kind:
                group.update(kind)
        if len(group)==before:
            return min(group)
    raise AssertionError(name)


def exclusions():
    prior = read(A/"exclusions.json")
    ban = set(prior["parent_ids"])
    users = set(prior["uploader_hashes"])
    for series in [read(D/"sources.json")["FSD"],*read(A/"sources.json").values(),
                   *read(A/"reserve.json")["parts"].values(),read(HERE/"evidence/parents.json")["groups"]]:
        for g in series:
            for r in g:
                users.add(r["uploader_hash"])
                ban.add(r["id"])
    for name in ("crowd","field","reply_inputs"):
        for r in read(A/(name+".json"))["recordings"]:
            users.add(r["author"])
            ban.update(re.findall(r"/sounds/([0-9]+)",r["source"]))
    return ban,users


def candidates():
    ban,used = exclusions()
    f0,f1 = K/"cache/opus_confirm",K/"cache/confirm"
    pinned = read(A/"exclusions.json")["inputs"]
    for source in (f0/"dev.csv",f1/"eval.csv",f0/"dev_clips_info_FSD50K.json",
                   f1/"eval_clips_info_FSD50K.json",f0/"tree.json",f1/"eval_files.json",D/"exclusions.json"):
        assert sha(source)==pinned[str(source)]
    users = {**read(f0/"dev_clips_info_FSD50K.json"),**read(f1/"eval_clips_info_FSD50K.json")}
    tree = {"dev":read(f0/"tree.json"),
            "eval":{Path(r["path"]).stem:[r["size"],r["lfs"]["oid"]] for r in read(f1/"eval_files.json")}}
    esc = set(read(D/"exclusions.json")["all_esc"])
    assert esc<=ban
    used.update(digest(users[i]["uploader"].casefold().encode()) for i in esc&users.keys() if users[i]["uploader"])
    eligible = []
    for folder,part in ((f0,"dev"),(f1,"eval")):
        for r in rows(folder/(part+".csv")):
            key = r["fname"]
            if key in ban or not users[key]["uploader"]:
                continue
            uid = digest(users[key]["uploader"].casefold().encode())
            if uid in used:
                continue
            size,h = tree[part][key]
            if not .3<=(size-44)/88200<=5.:
                continue
            tags = set(r["labels"].split(","))
            selected = tags & TARGETS.keys()
            if tags & VISIBLE.keys() or len(selected)!=1:
                continue
            label = selected.pop()
            eligible.append(dict(id=key,name=f"fsd-{key}.wav",target=label,source_label=label,
                 stem=f"Can you hear {TARGETS[label]}?",partition=part,sha256=h,bytes=size,
                 uploader_hash=uid,license=users[key]["license"],url=f"{FBASE}/{part}/{key}.wav",
                 strict=True,tags=sorted(tags)))
    return sorted(eligible,key=lambda x:x["id"])


def allocate():
    items = candidates()
    rng = random.Random(SEED)
    labels,users = defaultdict(list),defaultdict(set)
    for r in items:
        labels[r["target"]].append(r)
        users[r["uploader_hash"]].add(r["target"])
    # Round robin by name. Prefer uploaders with no alternative target class.
    for k in labels:
        labels[k].sort(key=lambda x:(len(users[x["uploader_hash"]]),rng.random()))
    chosen,taken = [],set()
    while len(chosen)<4*N:
        n = len(chosen)
        for name in sorted(labels,key=lambda k:rng.random()):
            r = next((x for x in labels[name] if x["uploader_hash"] not in taken),None)
            if r is not None:
                chosen.append(r)
                taken.add(r["uploader_hash"])
            if len(chosen)==4*N:
                break
        assert len(chosen)>n
    # Assign each sound family to distinct groups of lowest occupancy. Never pair related labels.
    by_family = defaultdict(list)
    for r in chosen:
        by_family[family(r["target"])].append(r)
    groups = [[] for _ in range(N)]
    for f in sorted(by_family,key=lambda k:(-len(by_family[k]),k)):
        seq = by_family[f]
        assert len(seq)<=N
        rng.shuffle(seq)
        order = sorted(range(N),key=lambda j:(len(groups[j]),rng.random()))
        for j,r in zip(order,seq):
            groups[j].append(r)
    for g in groups:
        rng.shuffle(g)
    plan = dict(seed=SEED,groups=groups,pool=dict(parents=len(items),uploaders=len(users),labels=len(labels),
            sha256=digest(json.dumps(items,sort_keys=True).encode())))
    validate(plan)
    return plan


def validate(plan):
    assert plan["seed"]==SEED and len(plan["groups"])==N
    banned,prior = exclusions()
    stems = {q["stem"] for c in read(D/"training.json") for q in c["questions"]}
    assert len(stems)==49
    users,parents,names = set(),set(),Counter()
    for g in plan["groups"]:
        assert len(g)==4 and len({family(r["target"]) for r in g})==4
        for r in g:
            k = r["target"]
            assert r["id"] not in banned|parents and r["uploader_hash"] not in prior|users
            assert r["source_label"]==k and r["stem"]==f"Can you hear {TARGETS[k]}?" and r["stem"] not in stems
            assert r["strict"] and .3<=(r["bytes"]-44)/88200<=5.
            assert set(r["tags"]) & TARGETS.keys()=={k} and not (set(r["tags"]) & VISIBLE.keys())
            assert r["name"]=="fsd-"+r["id"]+".wav" and re.fullmatch("[0-9a-f]{64}",r["sha256"])
            users.add(r["uploader_hash"])
            parents.add(r["id"])
            names[k]+=1
    assert len(parents)==len(users)==4*N and len(names)==plan["pool"]["labels"]
    return names


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze",action="store_true")
    args = parser.parse_args()
    design = allocate()
    print(design["pool"])
    print(dict(validate(design)))
    if args.freeze:
        OUT.mkdir(exist_ok=True,parents=True)
        freeze(PLAN,design)
        assert sha(PLAN)==PROPOSAL
        print("Source list",sha(PLAN))
