"""Do different human questions elicit the same wording when the supplied waveform matches?"""
from collections import Counter
from itertools import product
import re
from statistics import mean
from study import D,R,read,digest,write_fixed

def tokens(s,numbers):
    text=s.casefold()
    if not numbers:text=re.sub(r"\b\d+(?:\.\d+)?\b"," ",text)
    return re.findall(r"[a-z]+|\d+(?:\.\d+)?",text)

def sim(a,b,metric):
    one=tokens(a,metric!="no_numbers");two=tokens(b,metric!="no_numbers")
    if metric=="exact":return int(one==two and len(one)>=4)
    p=set(zip(one,one[1:]));q=set(zip(two,two[1:]))
    return len(p&q)/len(p|q) if p|q else 0.

def sign_check(ds):
    observed=mean(ds)
    null=[mean([x*s for x,s in zip(ds,signs)]) for signs in product((-1,1),repeat=len(ds))]
    return dict(mean=observed,p_random_matched_at_least=sum(v>=observed-1.e-12 for v in null)/len(null),
                positive=sum(v>1e-12 for v in ds),negative=sum(v< -1e-12 for v in ds),ties=sum(abs(v)<=1e-12 for v in ds))

def run():
    native=read(D/"qwen.json");src=read(R/"frozen.json")["cases"];plan=read(D/"frozen.json")["plan"]
    assert native["seal"]==digest(D/"frozen.json")
    assert native["rows"].keys()==plan.keys()==src.keys()
    clusters={}
    for k,r in plan.items():clusters.setdefault(r["cluster"],[]).append(k)
    paired=[sorted(ks) for ks in clusters.values() if len(ks)==2];assert len(paired)==9 and len(clusters)==10
    rows={};data={}
    for arm in ("bare","roles"):
        fixed_q=[]
        for k,r in native["rows"].items():
            a,b=[r["arms"][arm+"/"+v]["answer"] for v in ("aligned","donor")]
            fixed_q.append(dict(key=k,exact=tokens(a,True)==tokens(b,True),aligned_words=len(tokens(a,True)),donor_words=len(tokens(b,True))))
        out={}
        for metric in ("exact","bigrams","no_numbers"):
            comparisons=[]
            for left,right in paired:
                assert plan[left]["video"]==plan[right]["donor"] and plan[right]["video"]==plan[left]["donor"]
                def ans(k,side):return native["rows"][k]["arms"][arm+"/"+side]["answer"]
                la,ld,ra,rd=ans(left,"aligned"),ans(left,"donor"),ans(right,"aligned"),ans(right,"donor")
                same=[sim(la,rd,metric),sim(ld,ra,metric)]
                swapped=[sim(la,ra,metric),sim(ld,rd,metric)]
                comparisons.append(dict(keys=[left,right],same_question=src[left]["question"]==src[right]["question"],
                                   same_wave=same,different_wave=swapped,delta=mean(same)-mean(swapped)))
            distinct=[c for c in comparisons if not c["same_question"]]
            out[metric]=dict(contrasts=comparisons,all=sign_check([c["delta"] for c in comparisons]),
                distinct=sign_check([c["delta"] for c in distinct]))
        rows[arm]=out;data[arm]=dict(items=fixed_q,same_reply=sum(r["exact"] for r in fixed_q),mean_aligned_words=mean(r["aligned_words"] for r in fixed_q))
    write_fixed(D/"response_overlap.json",dict(code=digest(D/"response_overlap.py"),source=digest(D/"qwen.json"),plan=digest(D/"frozen.json"),fixed_question=data,
        reciprocal_pairs=rows,note="Exploratory text sensitivity; no correctness interpretation. Across the two target histories within each complete 2x2 block, compare similarity of responses that share versus mismatch the waveform. A fair independent swap per block tests label association, conditional on these answers. The three-cycle has no complete comparison. Numeric-free bigrams and nontrivial exact normalized replies are sensitivity checks."))
    for arm,tab in rows.items():print(arm,data[arm]["same_reply"],data[arm]["mean_aligned_words"],[(m,r["distinct"]) for m,r in tab.items()])
if __name__=="__main__":run()
