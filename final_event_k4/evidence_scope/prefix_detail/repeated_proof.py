"""Identify multiple sufficient prior turns and repeated complete answers supplying the same follow-up."""
from collections import Counter
from itertools import combinations
import re,sys
from paired import alternatives
from report import HERE,collect,read,digest,write_fixed,MODELS


def tokens(s):return tuple(re.findall(r"[a-z0-9]+",s.lower()))


def run(m):
    path=HERE/(m+"_report.json");rev=read(path)
    assert rev["archive"]==digest(HERE/(m+".json"))
    seal,packets,records=collect([m],True);extra=alternatives(packets["context"])
    paired=read(HERE/(m+"_paired.json"));assert paired["reviewed_sha"]==digest(path)
    cases={};groups={}
    for k in seal["keys"]:
        arms={}
        for cond,arm in records[m,k]["arms"].items():
            i=arm["context"];ctx=rev["labels"]["context"][i]
            h=packets["context"][i]["actual"]
            proof={int(z) for z in ctx["rows"].split("+") if z}
            singles=sorted({next(iter(p)) for p in [proof,*extra[i]] if len(p)==1})
            recurring=[]
            for a,b in combinations(singles,2):
                qa,aa=h[a-1];qb,ab=h[b-1]
                if tokens(qa)!=tokens(qb) and len(tokens(aa))>=6 and tokens(aa)==tokens(ab):recurring.append([a,b])
            fact=paired["rows"][k][cond];cite=set(arm["finals"]["fact/17"]["facts"])
            arms[cond]=dict(context=i,supported=ctx["prior"]=="supported",single_proofs=singles,repeated=recurring,
                cited_repeat=any(cite.intersection(pair) for pair in recurring) and fact["cited"],
                cited=fact["cited"],detail_grade=fact["detail_grade"],answer_grade=fact["answer_grade"])
        cases[k]=arms
    for g,keys in seal["cohorts"].items():
        groups[g]={}
        for cond in ("brief","detail"):
            rs=[cases[k][cond] for k in keys]
            groups[g][cond]=dict(n=len(rs),supported=sum(r["supported"] for r in rs),
                several_single_proofs=sum(len(r["single_proofs"])>=2 for r in rs),repeated=sum(bool(r["repeated"]) for r in rs),
                actual_cited_repeat=sum(r["cited_repeat"] for r in rs),
                corroboration_of_cited_repeat=dict(Counter(r["detail_grade"] for r in rs if r["cited_repeat"])))
    write_fixed(HERE/(m+"_repeated_proof.json"),dict(review=digest(path),paired=digest(HERE/(m+"_paired.json")),
        rows=cases,groups=groups,note="Post-hoc. Only an independently sufficient reviewed single turn counts. Exact normalized answers of at least six words to different prior questions define repetition. These are lower bounds; paraphrases and repeated substrings are not counted. Multiple earlier text witnesses use one physical recording."))
    print(m,groups)


if __name__=="__main__":
    for m in sys.argv[1:]:
        assert m in MODELS
        run(m)
