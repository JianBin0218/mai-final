"""Fresh controlled test. Selection uses only pinned source metadata."""
from collections import Counter
import sys
import re
from pathlib import Path

from availability import choose,read,sha,digest,rows,FBASE,VISIBLE,REQUIRED
from budget_design import K,HERE,OUT,freeze
from natural_sources import A,D
from review_sources import previous_human,previous_pcm,PARENTS,NATURAL

MIX=HERE/"evidence/mix"
ROOT=HERE/"build/mix/test"
SEEDS=(2026122101,2026122102)
TEST=MIX/"parents.json"


def pool():
    # Exclude fit and development uploaders. Track additional historical overlap.
    old=read(A/"exclusions.json")
    banned=set(old["parent_ids"])
    prior_users=set(old["uploader_hashes"])
    f0,f1=K/"cache/opus_confirm",K/"cache/confirm"
    for p in (f0/"dev.csv",f1/"eval.csv",f0/"dev_clips_info_FSD50K.json",f1/"eval_clips_info_FSD50K.json",
              f0/"tree.json",f1/"eval_files.json",D/"training.json",D/"sources.json",D/"exclusions.json"):
        assert sha(p)==old["inputs"][str(p)]
    users={**read(f0/"dev_clips_info_FSD50K.json"),**read(f1/"eval_clips_info_FSD50K.json")}
    tree={"dev":read(f0/"tree.json"),"eval":{Path(r["path"]).stem:[r["size"],r["lfs"]["oid"]]
                                         for r in read(f1/"eval_files.json")}}
    esc=set(read(D/"exclusions.json")["all_esc"])
    assert esc<=banned
    used={digest(users[i]["uploader"].casefold().encode()) for i in esc&users.keys() if users[i]["uploader"]}
    base=used.copy()
    primary=set()
    original=read(D/"sources.json")["FSD"]
    recent=read(PARENTS)["groups"]
    assert len(original)==64 and len(recent)==40
    base.update(c["uploader_hash"] for g in original[:32] for c in g)
    primary.update(c["uploader_hash"] for g in recent for c in g)
    for series in (original,read(HERE/"evidence/parents.json")["groups"],
                   read(HERE/"evidence/transfer/parents.json")["groups"],recent):
        for g in series:
            for c in g:
                used.add(c["uploader_hash"])
                banned.add(c["id"])
    for series in [*read(A/"sources.json").values(),*read(A/"reserve.json")["parts"].values()]:
        for g in series:
            for c in g:
                banned.add(c["id"])
                prior_users.add(c["uploader_hash"])
    for c in (previous_human()+read(NATURAL)["recordings"]+read(A/"crowd.json")["recordings"]
              +read(A/"reply_inputs.json")["recordings"]):
        used.add(c["author"])
        base.add(c["author"])
        banned.update(re.findall(r"/sounds/([0-9]+)",c["source"]))
        if c.get("id"):
            banned.add(c["id"])
    names={q["category"]:q["stem"] for c in read(D/"training.json") for q in c["questions"]}
    items=[]
    for folder,part in ((f0,"dev"),(f1,"eval")):
        for row in rows(folder/(part+".csv")):
            idx=row["fname"]
            if idx in banned or not users[idx]["uploader"]:
                continue
            uid=digest(users[idx]["uploader"].casefold().encode())
            size,h=tree[part][idx]
            if uid in base or not .3<=(size-44)/88200<=5.:
                continue
            tags=set(row["labels"].split(","))
            target=set(VISIBLE)&tags
            if len(target)!=1:
                continue
            label=target.pop()
            if label in REQUIRED and REQUIRED[label] not in tags:
                continue
            name=VISIBLE[label]
            items.append(dict(id=idx,name=f"fsd-{idx}.wav",target=name,stem=names[name],source_label=label,
                       partition=part,sha256=h,bytes=size,uploader_hash=uid,license=users[idx]["license"],
                       url=f"{FBASE}/{part}/{idx}.wav",strict=uid not in prior_users and uid not in used,previous=uid in used,last=uid in primary,tags=sorted(tags)))
    bad=set(map(tuple,old["training_pairs"]))
    return items,bad


def selection():
    items,bad=pool()
    first=choose([x for x in items if not x["last"]],bad,set(),32,SEEDS[0])
    used={x["uploader_hash"] for g in first for x in g}
    rest=choose(items,bad,used,16,SEEDS[1])
    groups=first+rest
    flat=[x for g in groups for x in g]
    assert len({x["id"] for x in flat})==len({x["uploader_hash"] for x in flat})==192
    assert all(len({r["target"] for r in g})==4 for g in groups)
    assert not any(tuple(sorted((a["target"],b["target"]))) in bad for g in groups for a in g[:2] for b in g[2:])
    return dict(seeds=list(SEEDS),protocol=sha(HERE/"mix_protocol.md"),previous=sha(PARENTS),
                eligible=len(items),users=len({r["uploader_hash"] for r in items}),
                labels=dict(Counter(x["target"] for x in flat)),last_overlap=sum(x["last"] for x in flat),
                outside_history=sum(x["strict"] for x in flat),groups=groups)


def prior():
    history=previous_pcm()
    history.update(r["pcm"] for r in read(OUT/"stress_audio.json")["recordings"])
    history.update(r["pcm"] for g in read(OUT/"waves.json")["groups"] for r in g["sources"])
    return history


if __name__=="__main__":
    assert __debug__
    if "select" in sys.argv:
        MIX.mkdir(exist_ok=True,parents=True)
        freeze(TEST,selection())
        print(sha(TEST),{k:v for k,v in read(TEST).items() if k!="groups"})
    if "audio" in sys.argv:
        from new_audio import create,download
        groups=read(TEST)["groups"]
        download(groups,ROOT)
        create(groups,prior(),ROOT,sha(TEST))
        freeze(MIX/"waves.json",read(ROOT/"waves.json"))
