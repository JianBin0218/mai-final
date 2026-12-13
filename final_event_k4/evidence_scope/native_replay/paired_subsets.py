"""Stratify the native prompt comparison by two independently fixed corroboration checks."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
CROSS=HERE.parent/"natural_crossover"
sys.path.insert(0,str(CROSS))
from report import ci
from select_pairs import read,digest,fixed

def run():
    archive=read(HERE/"all.json");pairs=read(CROSS/"panel.json")["pairs"];tags=read(CROSS/"acoustic_check.json")["pairs"]
    hist=read(CROSS/"history_audit.json")["rows"];profiles={r["id"]:r["kind"] for r in pairs}
    acoustic={r["id"]:r["concordant"] for r in tags};prior={(r["pair"],r["side"]):r["support"] for r in hist}
    assert profiles.keys()==acoustic.keys() and len(prior)==2*len(pairs)
    paired=archive["results"];groups={}
    for label in ("all","neither_prefix_settles","tag_concordant","both_checks","sound","music","speech"):
        ids=[]
        for k,kind in profiles.items():
            missing=all(prior[k,s]=="missing" for s in (0,1))
            if label=="all" or label==kind or label=="neither_prefix_settles" and missing or label=="tag_concordant" and acoustic[k] or label=="both_checks" and missing and acoustic[k]:ids.append(k)
        counts={};contrasts={}
        for a in ("flat","roles","bare","empty"):
            cells=[paired["semantic/"+a]["by_pair"][k] for k in ids]
            counts[a]=dict(n=len(ids),positive=sum(y==1 for x,y in cells),negative=sum(x==0 for x,y in cells),both=sum(c==[0,1] for c in cells))
        for a,b in (("bare","roles"),("empty","bare")):
            ds=[int(paired["semantic/"+a]["by_pair"][k]==[0,1])-int(paired["semantic/"+b]["by_pair"][k]==[0,1]) for k in ids]
            contrasts[a+"-"+b]=dict(gains=ds.count(1),losses=ds.count(-1),interval=list(map(float,ci({"pairs":ds}))))
        groups[label]=dict(keys=sorted(ids),arms=counts,paired=contrasts)
    fixed(HERE/"paired_subsets.json",dict(files={p.name:digest(p) for p in (HERE/"all.json",CROSS/"panel.json",CROSS/"acoustic_check.json",CROSS/"history_audit.json",HERE/"paired_subsets.py")},groups=groups,
        note="Post hoc subsets, not independent replications. Rank concordance uses a separate acoustic tagger; matched natural prefixes can differ across the two clips."))
if __name__=="__main__":run()
