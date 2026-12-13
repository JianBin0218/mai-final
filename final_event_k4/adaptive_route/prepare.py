import csv
import hashlib
import json
import random
import sys
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tasks import OUT,ROOT,WORDS
sys.path.insert(0,str((ROOT/"opus_confirm").resolve()))
from prepare_study import CACHE, download, metadata, digest
from encode import encode


def select(*, additional=(), random_seed=20261223, max_groups=32, max_class=4, catalog=None, start_counts=()):
    prior=[]
    for folder in ("confirm","read_length","split_store","opus_confirm","route_replication"):
        rows=json.loads((ROOT/folder/"manifest.json").read_text())
        prior.extend(rows if isinstance(rows,list) else rows["dev"]+rows["test"])
    prior.extend(additional)
    users={v["uploader"] for v in prior}
    ids={v["id"] for v in prior}
    ids.update(json.loads((ROOT/"query_transfer/urban/excluded_parents.json").read_text()))
    ids.update(a["fsID"] for a in csv.DictReader((ROOT/"query_transfer/urban/metadata.csv").open()))
    ids.update(p.name.split("-")[1] for p in (ROOT/"sources").glob("*-*-*-*.wav"))
    hashes={v["sha256"] for v in prior}
    if catalog is None:
        tree=metadata()
        info=json.loads((CACHE/"dev_clips_info_FSD50K.json").read_text())
        labels_path=CACHE/"dev.csv"
    else:
        tree, info, labels_path=catalog
    audio={}
    pool=defaultdict(list)
    for r in csv.DictReader(labels_path.open()):
        cid=r["fname"]; user=info[cid]["uploader"];size,h=tree[cid];sec=(size-44)/88200
        if not user or user in users or cid in ids or h in hashes or not 2.5<=sec<=18: continue
        labels=set(r["labels"].split(","))
        audio[cid]=(user,sec,labels,h)
        concepts=sorted(set(WORDS)&labels)
        for a in concepts:
            for b in concepts:
                if a!=b:pool[a,b].append(cid)
    rng=random.Random(random_seed)
    for p in pool.values(): rng.shuffle(p)
    out=[]; used=set(); used_hash=set(); orig=Counter(); targ=Counter(); pair=Counter()
    for initial in start_counts:
        orig[initial["wlabel"]]+=1; targ[initial["tlabel"]]+=1
    anchors={audio[c][0] for p in pool.values() for c in p}
    for group in range(max_groups):
        candidates=[k for k in sorted(pool) if orig[k[0]]<max_class and targ[k[1]]<max_class]
        candidates.sort(key=lambda k:(max(orig[k[0]],targ[k[1]]),orig[k[0]]+targ[k[1]],pair[tuple(sorted(k))],rng.random()))
        found=False
        for a,b in candidates:
            for first in pool[a,b]:
                user,sec,_,h=audio[first]
                if user in used or h in used_hash:continue
                taken=used|{user}; seen=used_hash|{h}; batch={(1,1):first}
                for bits in ((1,0),(0,1),(0,0)):
                    options=[k for k,(u,d,ls,ch) in audio.items() if u not in taken and ch not in seen and sec/1.41<=d<=sec*1.41 and (a in ls,b in ls)==bits]
                    if not options:break
                    safe=[k for k in options if audio[k][0] not in anchors]
                    k=rng.choice(sorted(safe or options));batch[bits]=k;taken.add(audio[k][0]);seen.add(audio[k][3])
                if len(batch)==4:
                    found=True; break
            if found:break
        if not found:break
        used=taken;used_hash=seen;orig[a]+=1;targ[b]+=1;pair[tuple(sorted((a,b)))]+=1
        for (x,y),cid in sorted(batch.items()):
            u,d,ls,ch=audio[cid]
            out.append(dict(id=cid,group=group,wlabel=a,tlabel=b,writer=f"Can you hear {WORDS[a][0]}?",old=x,new=y,uploader=u,path=str(CACHE/"audio"/(cid+".wav")),sha256=ch))
    assert (len(out)>=32 or catalog is not None) and len(used)==len(used_hash)==len(out)
    assert users.isdisjoint(used) and hashes.isdisjoint(used_hash) and ids.isdisjoint(r["id"] for r in out)
    return out,dict(prior_fsd_uploaders=len(users),banned_ids=len(ids),writer=dict(orig),target=dict(targ))


def main():
    rows,coverage=select()
    p=OUT/"manifest.json";body=json.dumps(rows,indent=2)+"\n"
    if p.exists():assert p.read_text()==body
    else:p.write_text(body)
    (OUT/"selection.json").write_text(json.dumps(dict(**coverage,manifest=digest(p),protocol=digest(OUT/"protocol.txt"),tasks=digest(OUT/"tasks.py")),indent=2)+"\n")
    print("frozen",len(rows),coverage,flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(download,rows))
        if not (OUT/"streams.json").exists():
            data=dict(pool.map(encode,rows))
            p=OUT/"streams.part";p.write_text(json.dumps(data,indent=2)+"\n");p.replace(OUT/"streams.json")
if __name__=="__main__":main()
