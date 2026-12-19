"""Metadata-only selections, followed by checksum-verified audio preparation."""
from collections import Counter
import sys
import zipfile
import re
from pathlib import Path

from availability import choose,read,sha,digest,rows,FBASE,VISIBLE,REQUIRED,save
from budget_design import K,HERE,OUT,WORK,DESIGN,PROTOCOL,freeze
from natural_sources import A,D,key,candidates,distinct,known_audio,exchange

SEED=2026122001
N=40
PRIOR=HERE/"evidence/natural"
FSD=WORK/"confirmation"
HUMAN=WORK/"stress"
PARENTS=OUT/"parents.json"
NATURAL=OUT/"stress.json"


def previous_human():
    prior=read(PRIOR/"sources.json")
    return prior["recordings"]+prior["support"]+read(A/"field.json")["recordings"]


def extra_human():
    old=previous_human()
    users={r["author"] for r in old}
    ids={r["id"] for r in old if "id" in r}
    names={key(r["file"]) for r in old}
    eligible=[c for c in candidates() if not(c["named"] or c["known_id"] or c["blocked"])
              and c["author"] not in users and c["id"] not in ids and key(c["file"]) not in names]
    mixed=[c for c in eligible if 0<sum(c["bits"])<4]
    chosen=distinct(mixed)
    for j,c in enumerate(chosen):
        c["key"]=f"x{j:03}"
    assert not ({q["author"] for q in chosen}&users)
    return dict(protocol=PROTOCOL,available=len(eligible),mixed=len(mixed),
                mixed_uploaders=len({r["author"] for r in mixed}),
                balanced=sum(sum(r["bits"])==2 for r in eligible),
                prior=sha(PRIOR/"sources.json"),recordings=chosen)


def controlled():
    # Start with the original parent exclusions. Some older *assessment* uploaders
    # are permitted, but never the same source or the main two cohorts' uploaders.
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
    for series in (read(D/"sources.json")["FSD"],read(HERE/"evidence/parents.json")["groups"],
                   read(HERE/"evidence/transfer/parents.json")["groups"]):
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
            if uid in used or not .3<=(size-44)/88200<=5.:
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
                       url=f"{FBASE}/{part}/{idx}.wav",strict=uid not in prior_users,tags=sorted(tags)))
    bad=set(map(tuple,old["training_pairs"]))
    selected=choose(items,bad,set(),N,SEED)
    assert selected is not None, (len(items),len({r["uploader_hash"] for r in items}))
    flat=[x for g in selected for x in g]
    assert len({x["id"] for x in flat})==len({x["uploader_hash"] for x in flat})==4*N
    assert all(len({v["target"] for v in g})==4 for g in selected)
    assert not any(tuple(sorted((a["target"],b["target"]))) in bad for g in selected for a in g[:2] for b in g[2:])
    return dict(seed=SEED,protocol=PROTOCOL,prior=sha(A/"exclusions.json"),eligible=len(items),
        eligible_users=len({x["uploader_hash"] for x in items}),earlier_uploaders=sum(not x["strict"] for x in flat),
        labels=dict(Counter(r["target"] for r in flat)),groups=selected)


def human_audio():
    import soundfile as sf
    from crowd_data import pinned
    from render import fingerprint
    rows=read(NATURAL)["recordings"]
    seen=previous_pcm()
    HUMAN.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(pinned("audio_files.zip")) as z:
        members={key(Path(p).name):p for p in z.namelist() if p.endswith(".wav") and "__MACOSX" not in p}
        for c in rows:
            filename=members[key(c["file"])]
            payload=z.read(filename)
            dest=HUMAN/(c["key"]+".wav")
            if not dest.is_file():
                dest.write_bytes(payload)
            assert sha(dest)==digest(payload)
            info=sf.info(dest)
            pcm=fingerprint(dest)
            assert pcm not in seen and 0<info.duration<31
            seen.add(pcm)
            c.update(duration=info.duration,path=str(dest),pcm=pcm,wave=sha(dest),member_in_zip=filename)
    swaps=exchange(rows)
    freeze(OUT/"stress_audio.json",dict(selection=sha(NATURAL),recordings=rows,swaps=swaps))
    print("intact new human recordings",len(rows),Counter(sum(x["bits"]) for x in rows))


def previous_pcm():
    return known_audio()|{r["pcm"] for r in read(PRIOR/"audio.json")["files"].values()}


def materialize():
    from new_audio import create,download
    records=read(PARENTS)["groups"]
    download(records,FSD)
    history=previous_pcm()|{r["pcm"] for r in read(OUT/"stress_audio.json")["recordings"]}
    create(records,history,FSD,sha(PARENTS))
    freeze(OUT/"waves.json",read(FSD/"waves.json"))


if __name__=="__main__":
    assert sha(DESIGN)==PROTOCOL and __debug__
    if "select" in sys.argv:
        freeze(NATURAL,extra_human())
        print("stress", {k:v for k,v in read(NATURAL).items() if k!="recordings"})
        freeze(PARENTS,controlled())
        print("quartets",{k:v for k,v in read(PARENTS).items() if k!="groups"})
        print(sha(PARENTS),sha(NATURAL))
    if "audio" in sys.argv:
        human_audio()
        materialize()
