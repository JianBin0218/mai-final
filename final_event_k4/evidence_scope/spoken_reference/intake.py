"""Build a transcript-only observed clarification follow-up on independent ICSI meetings."""
from pathlib import Path
import csv
import json
import re
import sys

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/"spoken_repairs"))
# intake_meetings imports an AVSD module also named intake; resolve it ahead of this script.
sys.path.insert(0,str(D.parent))
from intake_meetings import transcripts, read, sha, fixed, CACHE, HERE

WHICH=re.compile(r"\b(which one[s]?|which of (?:them|those|these)|which of the two)\b", re.I)
CHOICE=re.compile(r'\b(?:you mean|you said|you say)\b.{2,55}\bor\b.{2,35}\?',re.I)


def collect():
    used={r['meeting'] for r in read(HERE/'windows.json')['cases']}
    meetings=transcripts()
    cases=[]
    for m,rows in meetings.items():
        if m in used:
            continue
        for i,r in enumerate(rows):
            if "?" not in r["text"] or not (WHICH.search(r["text"]) or CHOICE.search(r["text"])):
                continue
            cases.append(dict(key=f"{m}-{r['id']}",meeting=m,query=r,
                prior=[x for x in rows[:i] if r["start"]-45<=x["start"] and x["end"]<=r["start"]][-9:],
                following=[x for x in rows[i+1:] if r["start"]<=x["start"]<=r["end"]+20][:12]))
    obj=dict(annotation_sha256=sha(CACHE/"original.zip"),excluded=sorted(used),meetings=len(meetings)-len(used),cases=cases)
    fixed(D/"sources.json",obj)
    print(len(cases),len({c['meeting'] for c in cases}),obj["meetings"])


def show(stage,lo,hi):
    for c in read(D/"sources.json")["cases"][lo:hi]:
        print("\n"+c["key"])
        if stage=="before":
            for r in c["prior"]: print(" ",r["speaker"],r["text"][:380])
        print("?",c["query"]["speaker"],c["query"]["text"])
        if stage=="after":
            for r in c["following"]: print(r["id"],r["speaker"],r["text"][:380])

if __name__=="__main__":
    if sys.argv[1]=="collect": collect()
    else: show(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
