from hashlib import sha256
from pathlib import Path
import json
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from human_multitopic.screen import CACHE, OUT, EXPLICIT, FAMILIES, digest, exclude, read, write_fixed

INDIRECT = re.compile(r"\b(it|that|those|this|them|they|he|she|his|her|both|one|other|either|first|last|again|still|also)\b", re.I)
PROPERTY = re.compile(r"\b(say|saying|language|loud|quiet|coming from|how long|which|continue|repeat|any more|what kind|what type|same)\b", re.I)
POLAR = re.compile(r"^(yes|no|yep|nope|yeah|not really|i (can't|cannot|don't))\b", re.I)
ACOUSTIC = re.compile(r"\b(hear\w*|heard|audible|audio|sounds?|noise\w*|talk\w*|music|singing|song\w*|voices?|speaking|spoke|says?|said|laugh\w*|sneez\w*|cough\w*|ringing|barking|beeping)\b", re.I)

def hash_id(text):
    return sha256(("local-avsd-ref-v1/" + text).encode()).hexdigest()

def collect():
    src = CACHE / "CAP.json"
    assert digest(src) == read(OUT/"intake.json")["sha256"][src.name]
    maps = {v:k for k,v in read(CACHE/"dict_charades_mapping.json").items()}
    used = exclude() | {r["video"] for r in read(OUT/"human_multitopic/screen.json")["cases"].values()}
    pools = {"multiple":[], "other":[]}
    for release, turns in read(src).items():
        video = maps[release]
        if video in used:
            continue
        for j in range(1,len(turns)):
            prev = turns[j-1]
            q = turns[j]["question"]
            if not (ACOUSTIC.search(prev["answer"]) or ACOUSTIC.search(prev["question"]) and POLAR.search(prev["answer"])):
                continue
            if not (INDIRECT.search(q) or PROPERTY.search(q)):
                continue
            families = set()
            for t in turns[max(0,j-3):j]:
                text = t["question"]+" "+t["answer"]
                if ACOUSTIC.search(text):
                    families.update(k for k,p in FAMILIES.items() if p.search(text))
            group = "multiple" if len(families)>=2 else "other"
            key = video+"-"+str(j)
            packet = [[t["question"],t["answer"]] for t in turns[:j]]+[[q]]
            pools[group].append((hash_id(key), video, release, j, packet))
    selected = {}; masked = {}; seen=set()
    for group, records in pools.items():
        count = 0
        for _,video,release,j,packet in sorted(records):
            if video in seen:
                continue
            seen.add(video)
            k=hash_id(json.dumps(packet,ensure_ascii=False))
            selected[k]=dict(video=video,release=release,turn=j,stratum=group)
            masked[k]=packet
            count+=1
            if count==18:
                break
    assert len(seen)==len(masked)==36 and not used&seen
    write_fixed(HERE/"selection.json",dict(excluded=len(used),pool_recordings={g:len({r[1] for r in rs}) for g,rs in pools.items()},
        files={str(p):digest(p) for p in (HERE/"PROTOCOL.md",Path(__file__),OUT/"human_multitopic/screen.json",src,CACHE/"dict_charades_mapping.json")},cases=selected))
    write_fixed(HERE/"packets.json",dict(selection=digest(HERE/"selection.json"),rows=masked))
    return masked

if __name__=="__main__":
    rows=collect()
    for i,(k,turns) in enumerate(sorted(rows.items()),1):
        if len(sys.argv)>1 and int(sys.argv[1])<=i<=int(sys.argv[2]):
            print(i,k[:10])
            for j,t in enumerate(turns,1):print(j," | ".join(t))
