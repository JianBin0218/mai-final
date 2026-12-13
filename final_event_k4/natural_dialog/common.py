"""Free-written conversations are data. No prompt is built by substituting an event name."""
import hashlib
import json
import random
from pathlib import Path

ROOT=Path("final_event_k4")
OUT=ROOT/"natural_dialog"
PREV=ROOT/"adaptive_route"
MODELS=("voxtral","qwen","dasheng")
SEEDS=(17,23,41)
LIVE=("full","relation","polarity","listen")
ARMS=(*LIVE,"median","permuted")


def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,value):
    data=json.dumps(value,indent=2,allow_nan=False)+"\n"
    tmp=path.with_suffix(".part");tmp.write_text(data);tmp.replace(path)


def parse():
    result={}
    for line in (OUT/"dialogues.txt").read_text().splitlines():
        if not line.strip():continue
        g,opening,*turns=line.strip().split("|")
        path=[]
        for item in turns:
            code,text=item.split(" ",1)
            assert code[:1] in ("o","n") and code[1] in "+-" and code[2:] in ("","@")
            choices=text.split(" ~ ")
            assert len(choices) in (1,2) and all(q.endswith("?") for q in choices)
            path.append(dict(role="old" if code[0]=="o" else "new",invert=int(code[1]=="-"),context=code.endswith("@"),yes=choices[0],no=choices[-1]))
        assert opening.endswith("?") and len(path)>=3
        result.setdefault(int(g),[]).append(dict(opening=opening,turns=path))
    return result


def transcript(history,q):
    return "\n".join([word for old,answer in history for word in ("User: "+old,"Assistant: "+("Yes." if answer else "No."))]+["User: "+q,"Answer the last user question."])


def bind():
    records=read(OUT/"pool.json")
    scripts=parse()
    assert set(scripts)=={c["group"] for c in records} and all(len(v)==4 for v in scripts.values())
    used=set()
    for v in scripts.values():
        for d in v:
            lines={d['opening']}|{s[k] for s in d["turns"] for k in ("yes","no")}
            assert used.isdisjoint(lines),lines&used
            used|=lines
    rng=random.Random(202612241)
    for g in sorted(scripts):
        order=list(range(4));rng.shuffle(order)
        rs=sorted([v for v in records if v["group"]==g],key=lambda c:c["id"])
        for c,j in zip(rs,order):
            d=scripts[g][j]
            c.update(writer=d["opening"],turns=d["turns"],story=f"{g}.{j}")
    return records
