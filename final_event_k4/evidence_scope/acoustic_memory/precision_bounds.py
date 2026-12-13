"""Bound the unquantized decision using only the stored byte and the frozen development scores."""
from collections import Counter
from math import nextafter
from memory import HERE, CROSS, KINDS, fixed, read, digest


def full_precision(score, largest_negative, smallest_positive):
    if score<=largest_negative and score<smallest_positive:return "No"
    if score>=smallest_positive and score>largest_negative:return "Yes"
    return "defer"


def possible(value, negative, positive):
    low=max(0,(value-.5)/255)
    high=min(1,(value+.5)/255)
    probes={low,high}
    for boundary in (negative,positive):
        for s in (boundary,nextafter(boundary,0.),nextafter(boundary,1.)):
            if low<=s<=high:probes.add(s)
    return sorted({full_precision(s,negative,positive) for s in probes})


def main():
    dev=read(CROSS/"acoustic_check.json")["pairs"]
    bounds={}
    for kind in KINDS:
        pairs=[p for p in dev if p["kind"]==kind]
        n=max(p["negative"] for p in pairs);y=min(p["positive"] for p in pairs)
        bounds[kind]=[n,y]
        for p in pairs:
            for side in ("negative","positive"):
                s=p[side];assert full_precision(s,n,y) in possible(round(255*s),n,y)
    panel=read(HERE/"header_outcomes.json")["rows"]
    data={p["video"]:p["values"] for p in read(HERE/"archives.json")["clips"]}
    sources={c["key"]:c for c in read(HERE/"sample.json")["cases"]}
    result=[]
    for p in panel:
        if p["group"]!="narrow":continue
        k=p["kind"];b=data[sources[p["key"]]["video"]][KINDS.index(k)]
        choices=possible(b,*bounds[k])
        result.append(dict(key=p["key"],kind=k,truth=p["truth"],byte=b,quantized=p["aligned"] or "defer",
                           fp_choices=choices,invariant=choices==[p["aligned"] or "defer"]))
    errors=[r for r in result if r["truth"] in ("yes","no") and r["quantized"]!="defer" and r["quantized"].lower()!=r["truth"]]
    obj=dict(header_sha=digest(HERE/"header_outcomes.json"),development_sha=digest(CROSS/"acoustic_check.json"),
             errors=len(errors),errors_invariant=sum(v["invariant"] for v in errors),narrow=len(result),invariant=sum(v["invariant"] for v in result),
             largest_negative_smallest_positive=bounds,rows=result)
    fixed(HERE/"precision_audit.json",obj)
    print(obj["errors_invariant"],"/",len(errors),"reference disagreements persist for all full-precision values in the stored bin;",
          obj["invariant"],"/",len(result),"decisions invariant")


if __name__=="__main__":main()
