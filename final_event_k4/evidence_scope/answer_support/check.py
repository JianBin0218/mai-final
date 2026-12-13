"""Verify a specific answer against both possible polarities of an acoustic follow-up."""
from itertools import chain
import math
from pathlib import Path
import sys
import time

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from actions import binary
from fact_reader import FactReader
import torch


def logit(p):
    p=min(max(p,1e-6),1-1e-6)
    return math.log(p/(1-p))


def requests(history,q,indices,masked):
    context="\n".join(f"Earlier question: {history[i-1][0]}? Earlier answer: "+
                      ("[no answer available]" if masked else history[i-1][1]) for i in indices)
    prompts=[]
    for bit in ("Yes","No"):
        prompts.append(f"{context}\nNew question: {q}?\nDoes the earlier speaker's answer establish that "
                       f"the answer to the new question is {bit}? A related topic alone is insufficient. Answer yes or no.")
    for bit in ("Yes","No"):
        prompts.append(f"{context}\nNew question: {q}?\nCould the answer to the new question be {bit} "
                       "while everything the earlier speaker actually reported remains true? Answer yes or no.")
    return prompts


@torch.inference_mode()
def score(model,history,q):
    start=time.monotonic()
    if not history or not binary(q):
        return dict(candidates=[],eligible=False,ms=(time.monotonic()-start)*1000)
    items=[text for question,answer in history for text in
           (answer,f"Question: {question}? Answer: {answer}.",f"Question: {question}? Answer: answer missing.")]
    ranked=model.rank(q,items)
    ranks=[.55*ranked[i]+.45*ranked[i+1]-.15*ranked[i+2] for i in range(0,len(items),3)]
    top=sorted(range(1,len(history)+1),key=lambda i:-ranks[i-1])[:2]
    groups=[[i] for i in top]+([sorted(top)] if len(top)==2 else [])
    candidates=[]
    for indices in groups:
        prompts=list(chain.from_iterable(requests(history,q,indices,masked) for masked in (False,True)))
        values=list(map(logit,model.verifies(prompts)))
        yes,no,py,pn,my,mn,mpy,mpn=values
        for label,sign in (("yes",1),("no",-1)):
            support=sign*(yes-no);possible=sign*(py-pn)
            # Positive relative margins alone may assign an unsupported answer if neither label is warranted.
            warrant=yes if sign==1 else no
            incompatible=-pn if sign==1 else -py
            absolute=min(support,possible,warrant,incompatible)
            attributed=min(absolute,support-sign*(my-mn),possible-sign*(mpy-mpn))
            candidates.append(dict(facts=indices,answer=label,absolute=absolute,attributed=attributed,
                                   direct=support,possibility=possible,logits=values))
    return dict(eligible=True,candidates=candidates,ranking=ranks,ms=(time.monotonic()-start)*1000)


def decision(row,variant,threshold):
    if not row["candidates"]:return None
    top=max(row["candidates"],key=lambda c:(c[variant],-len(c["facts"])))
    return top if top[variant]>threshold else None
