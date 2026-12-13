"""Sample new meetings independent of all earlier candidate episodes and route outcomes."""
from collections import Counter
import hashlib
from pathlib import Path
import re
import sys

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/"spoken_repairs"))
sys.path.insert(0,str(D.parent))
from intake_meetings import transcripts, read, sha, fixed, CACHE, HERE

REPEAT=re.compile(r"\b(?:pardon|sorry|come again|say .*again|repeat|didn t (?:hear|catch)|what did you say|what was that|what was the word)\b|^(?:what|huh)$")
REFERENCE=re.compile(r"\b(?:who (?:is|s|was|do you mean)|which (?:one|of|[a-z]+ do you mean)|what (?:do you mean|does that mean|is that|s that|is it called)|(?:you mean|are you talking about|do you mean))\b")
STOP=set("that this what where when which how there then them well have know right about mean really like they think like that yeah okay some with from would more just want your were going something thing these those both said does again could exactly".split())


def sample():
    data=transcripts()
    excluded=({r["meeting"] for r in read(HERE/"candidates.json")["rows"]}|
              {r["meeting"] for r in read(D/"sources.json")["cases"]})
    assert len(data.keys()-excluded)==22
    records=[];coverage=Counter()
    for m in sorted(data.keys()-excluded):
        pool={}
        for i,q in enumerate(data[m]):
            if "?" not in q["text"]:continue
            s=re.sub(r"[^a-z0-9]+"," ",q["text"].lower()).strip()
            if not s or len(s.split())>32:continue
            rows=data[m]
            prev=[r for r in rows[max(0,i-50):i] if q["start"]-45<=r["start"] and r["end"]<=q["start"]]
            other=next((r for r in reversed(prev) if r["speaker"]!=q["speaker"]),None)
            if other is None:continue
            words={w for w in s.split() if len(w)>=4 and w not in STOP}
            echo=(len(s.split())<=7 and words & set(re.findall(r"[a-z0-9]+",other["text"].lower())))
            tag="repeat" if REPEAT.search(s) else "reference" if REFERENCE.search(s) else "echo" if echo else None
            if not tag:continue
            coverage[tag]+=1
            k=f"{m}-{q['id']}"
            order=hashlib.sha256(("clarifying-turn-2026/"+k).encode()).hexdigest()
            if tag in pool and order>=pool[tag][0]:continue
            future=[r for r in rows[i+1:] if q["start"]<=r["start"]<=q["end"]+20][:12]
            pool[tag]=(order,dict(key=k,meeting=m,stratum=tag,query=q,prior=prev[-9:],following=future))
        records.extend(v[1] for v in pool.values())
    obj=dict(excluded=sorted(excluded),archive=sha(CACHE/"original.zip"),code=sha(Path(__file__)),
             matched=coverage,rows=sorted(records,key=lambda r:r["key"]))
    fixed(D/"transfer_sample.json",obj)
    print("22 meetings; matched",coverage,"retained",len(records),Counter(r["stratum"] for r in records))


def show(a,b):
    for c in read(D/"transfer_sample.json")["rows"][a:b]:
        print("\n",c["key"],c["query"]["speaker"],c["query"]["text"])
        for direction,rows in (("B",c["prior"][-5:]),("A",c["following"])):
            for r in rows:print(direction,r["id"],r["speaker"],r["text"][:230])

if __name__=="__main__":
    if sys.argv[1]=="collect":sample()
    else:show(int(sys.argv[2]),int(sys.argv[3]))
