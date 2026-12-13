from hashlib import sha256
from pathlib import Path
import sys
import json

HERE=Path(__file__).resolve().parent
CROSS=HERE.parent/"natural_crossover"
sys.path.insert(0,str(CROSS))
from select_pairs import classify, fixed, read, digest, CACHE, OUT

KINDS=("sound","music","speech")


def pack(segments):
    scores=(max(1-s["Silence"] for s in segments),max(s["Music"] for s in segments),max(s["Speech"] for s in segments))
    assert all(0<=s<=1 for s in scores)
    return bytes(round(255*s) for s in scores)


def query(archive,question,thresholds):
    assert len(archive)==3
    intent=classify(question)
    if intent is None:return None
    value=archive[KINDS.index(intent)]
    low,high=thresholds[intent]
    if value<=low:return "No"
    if value>=high:return "Yes"
    return None


def freeze():
    check=read(CROSS/"acoustic_check.json")
    outputs={r["video"]:pack(r["segments"]) for r in check["rows"]}
    panel=read(CROSS/"panel.json")["pairs"]
    thresholds={}; counts={}
    for i,kind in enumerate(KINDS):
        groups=[[outputs[p["cases"][s]["video"]][i] for p in panel if p["kind"]==kind] for s in (0,1)]
        negative,positive=groups
        lo=min(max(negative),min(positive)-1)
        hi=max(min(positive),max(negative)+1)
        thresholds[kind]=[lo,hi]
        counts[kind]=dict(negative=len(negative),positive=len(positive),
                          negative_hits=sum(v<=lo for v in negative),positive_hits=sum(v>=hi for v in positive))
        assert lo<hi
    fixed(HERE/"frozen.json",dict(files={str(p):digest(p) for p in (Path(__file__),CROSS/"select_pairs.py",CROSS/"panel.json",
                                         CROSS/"acoustic_check.json",CROSS/"tagger_weights.json",HERE/"PROTOCOL.md")},
                                  thresholds=thresholds,development=counts))
    print(thresholds,counts)


if __name__=="__main__":freeze()
