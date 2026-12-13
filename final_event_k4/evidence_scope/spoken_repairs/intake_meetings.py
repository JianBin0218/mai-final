"""Locate natural spoken repair requests without treating disfluencies as proof of ambiguity."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from intake import CACHE as AVSD

CACHE=AVSD.parent/"icsi"
URL="https://groups.inf.ed.ac.uk/ami/ICSICorpusAnnotations/ICSI_original_transcripts.zip"
DOM="https://groups.inf.ed.ac.uk/ami/ICSIsignals/NXT/"
ASK=re.compile(r"\b(?:what (?:did|do) (?:you|he|she) (?:just )?say|say (?:it|that|the last [a-z]+) (?:once )?again|repeat (?:that|the last|the question|what (?:you|he|she))|(?:did|what were) you say(?:ing)?|you said (?:what|which)|what was (?:that word|the word you|that last)|didn t (?:quite )?(?:catch|hear) (?:that|you|what)|can t (?:quite )?hear you)\b")
DEIXIS=re.compile(r"\b(?:which (?:one|ones|person|sound) (?:do|did) you mean|what do you mean by that|who (?:do|did) you mean|(?:what|who) are you referring to)\b")
SOUND=re.compile(r"\b(?:what(?: s| is| was) (?:that|the|this) (?:sound|noise)|did you (?:just )?hear (?:that|the|a)|(?:someone|who|what) (?:just )?(?:sneezed|laughed|rang|beeped)|what did (?:that|it) sound like|is that (?:the )?(?:phone|mic|fan|noise))\b")
BRIEF=re.compile(r"^(?:what|pardon(?: me)?|sorry(?: what| which one)?|i beg your pardon|which one)\s*\?$",re.I)


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fixed(p,obj):
    if p.exists():assert read(p)==obj
    else:p.write_text(json.dumps(obj,indent=2)+"\n")


def transcripts():
    out={}
    with zipfile.ZipFile(CACHE/"original.zip") as archive:
        for name in sorted(archive.namelist()):
            if not re.fullmatch(r"transcripts/[A-Z][a-z]{2}\d{3}\.mrt",name):continue
            root=ET.fromstring(archive.read(name));meeting=root.get("Session")
            assert name.endswith("/"+meeting+".mrt") and meeting not in out
            rows=[]
            for i,s in enumerate(root.iter("Segment")):
                t=" ".join(" ".join(s.itertext()).split())
                if t:
                    rows.append(dict(id=i,start=float(s.attrib["StartTime"]),end=float(s.attrib["EndTime"]),
                                     speaker=s.get("Participant"),text=t))
            out[meeting]=sorted(rows,key=lambda r:(r["start"],r["id"]))
    assert len(out)==75
    return out


def collect():
    data=transcripts()
    candidates=[];brief=[]
    for meeting,rows in data.items():
        for r in rows:
            raw=r["text"];t=re.sub(r"[\W_]+"," ",raw.lower()).strip()
            marks=[k for k,p in (("repeat",ASK),("referent",DEIXIS),("sound",SOUND)) if p.search(t)]
            k=f"{meeting}-{r['id']}"
            item=dict(key=k,meeting=meeting,id=r["id"],start=r["start"],end=r["end"],marks=marks)
            if marks:candidates.append(item)
            elif BRIEF.fullmatch(raw.strip()):
                brief.append(dict(item,marks=["brief"]))
    # Bound high-frequency minimal forms without replacing any explicit match. Cap one minimal form per meeting.
    order=lambda r:hashlib.sha256(("icsi/repair/brief/"+r["key"]).encode()).hexdigest()
    taken=set()
    for r in sorted(brief,key=order):
        if r["meeting"] in taken:continue
        candidates.append(r);taken.add(r["meeting"])
        if len(taken)==24:break
    obj=dict(annotation_url=URL,annotation_sha256=sha(CACHE/"original.zip"),meetings=75,
             total_brief=len(brief),selected_brief=len(taken),rows=sorted(candidates,key=lambda r:r["key"]))
    fixed(HERE/"candidates.json",obj)
    print(len(candidates),len(brief),len(taken),flush=True)


def show(a,b):
    data=transcripts()
    for s in read(HERE/"candidates.json")["rows"][a:b]:
        r=next(x for x in data[s["meeting"]] if x["id"]==s["id"])
        lo,hi=r["start"],r["end"]
        history=[x for x in data[s["meeting"]] if x["end"]<=lo and x["start"]>=lo-24]
        overlap=[x for x in data[s["meeting"]] if x["start"]<lo<x["end"]]
        future=[x for x in data[s["meeting"]] if lo<=x["start"]<hi+15 and x["id"]!=r["id"]]
        print("\n",s["key"],"Q",r["speaker"],r["text"])
        for prefix,rows in (("B",history[-4:]),("X",overlap),("A",future[:5])):
            for x in rows:print(prefix,x["id"],x["speaker"],x["text"][:235])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("cmd",choices=("collect","show"))
    p.add_argument("first",nargs="?",type=int,default=0);p.add_argument("last",nargs="?",type=int,default=200)
    x=p.parse_args()
    if x.cmd=="collect":collect()
    else:show(x.first,x.last)
