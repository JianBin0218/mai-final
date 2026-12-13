from collections import Counter
from hashlib import sha256
import json,re,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from intake import CACHE,OUT
from trace_cost import digest,read
from shared_gate import write_fixed

FAMILIES = {
 "speech":r"talk\w*|spoken|spoke|speak\w*|voice\w*|conversation|says?|saying",
 "music":r"music|song\w*|singing|instrument\w*|melody",
 "laugh":r"laugh\w*|chuckl\w*|giggl\w*", "sneeze":r"sneez\w*", "cough":r"cough\w*",
 "cry":r"crying|cries|sobbing", "foot":r"footsteps?|walking sounds?|shuffling",
 "water":r"water|rain\w*|faucet|sink running", "motor":r"machine|motor|vacuum\w*|engine|dryer",
 "alarm":r"ringing|buzz\w*|alarm|beep\w*|honk\w*|horns?", "impact":r"bang\w*|knock\w*|clap\w*|slam\w*|clink\w*",
 "device":r"tv|television|radio|computer|laptop", "animal":r"bark\w*|meow\w*|chirp\w*",
 "movement":r"rustl\w*|crinkl\w*|rattl\w*|crunch\w*|creak\w*", "air":r"wind|thunder|whistl\w*"
}
FAMILIES={k:re.compile(r"\b(?:"+v+r")\b",re.I) for k,v in FAMILIES.items()}
EXPLICIT=re.compile(r"\b(?:hear\w*|heard|audio|audible|sounds?|noise\w*|music|spea\w*|talk\w*|language|voices?|laugh\w*|cough\w*|sneez\w*|say|saying|sing\w*|song\w*|listening)\b",re.I)
REL=re.compile(r"\b(?:which|those|that|again|else|other|both|same|first|last|second|earlier|instead|before|after|where.*from|what kind|what type|how long)\b",re.I)
PRIOR=("sample.json","polar_readout/sample.json","answer_support/sample.json","acoustic_memory/sample.json",
       "human_followups/sample.json","human_repairs/candidates.json","human_repairs/decisions.json","natural_crossover/candidates.json")


def h(s):return sha256(("rich-human-v1/"+s).encode()).hexdigest()


def exclude():
    ids=set()
    for fn in PRIOR:
        d=read(OUT/fn)
        if fn.startswith("natural_crossover"):items=[r for p in d["pairs"] for r in p["cases"]]
        else:
            items=next(d[k] for k in ("samples","rows","cases") if k in d)
            if isinstance(items,dict):items=list(items.values())
        for r in items:ids.add(r["video"] if "video" in r else r["key"].split("-")[0])
    return ids


def screen():
    src=read(CACHE/"CAP.json");mapping={v:k for k,v in read(CACHE/"dict_charades_mapping.json").items()}
    assert digest(CACHE/"CAP.json")==read(OUT/"intake.json")["sha256"]["CAP.json"]
    used=exclude();pool=[]
    for rel,dialog in src.items():
        video=mapping[rel]
        if video in used:continue
        families=set();audrows=0
        for j,t in enumerate(dialog):
            q=t["question"];key=f"{video}-{j}"
            bucket="explicit" if EXPLICIT.search(q) else "implicit" if REL.search(q) else None
            if bucket and len(families)>=3 and j>=3:
                pool.append((bucket,-len(families),-audrows,h(key),dict(key=key,video=video,release=rel,turn=j,bucket=bucket,
                                                              families=sorted(families),acoustic_rows=audrows)))
            text=q+" "+t["answer"]
            if EXPLICIT.search(text) or any(FAMILIES[k].search(text) for k in ("alarm","impact","animal","movement")):
                labels={k for k,v in FAMILIES.items() if v.search(text)}
                families.update(labels)
                audrows+=bool(labels)
    selected=[];seen=set()
    for bucket in ("explicit","implicit"):
        n=0
        for row in sorted(pool,key=lambda x:x[:4]):
            if row[0]!=bucket:continue
            r=row[-1]
            if r["video"] in seen:continue
            seen.add(r["video"]);selected.append(r);n+=1
            if n==48:break
    assert not seen&used and len(seen)==len(selected)
    bank={};mapping={}
    for r in selected:
        d=src[r["release"]];j=r["turn"]
        packet=[[t["question"],t["answer"]] for t in d[:j]]+[[d[j]["question"]]]
        kid=h("mask/"+json.dumps(packet,ensure_ascii=False));assert kid not in bank
        bank[kid]=packet;mapping[kid]=r
    write_fixed(HERE/"screen.json",dict(files={str(f):digest(f) for f in (Path(__file__),HERE/"PROTOCOL.md",OUT/"topic_coverage/PROTOCOL.md",CACHE/"CAP.json",*(OUT/n for n in PRIOR))},
                    excluded=len(used),candidates=len(pool),recordings=len({v[-1]["video"] for v in pool}),cases=mapping))
    write_fixed(HERE/"packets.json",dict(screen=digest(HERE/"screen.json"),packets=bank))
    return bank


if __name__=="__main__":
    b=screen()
    if len(sys.argv)>1:
        for n,k in enumerate(sorted(b),1):
            if int(sys.argv[1])<=n<=int(sys.argv[2]):
                print(n,k[:16])
                for j,x in enumerate(b[k],1):print(j," | ".join(x))
    else:print(len(b),"independent recordings for blinded screening")
