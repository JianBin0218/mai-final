"""Extract explicit global/existential audibility implications, with attributable source turns."""
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"natural_crossover"))
from select_pairs import classify

SCOPE=re.compile(r"\b(?:else|other|except|besides|only|throughout|always|whole time|beginning|end|when|while|before|after|then|part|anymore|still|louder|clearly|beside|behind)\b")
UNCERTAIN=re.compile(r"\b(?:maybe|perhaps|probably|possibly|might|guess|think|not sure|hard to (?:hear|tell)|cannot tell|can t tell|if|seems like)\b")
EXCEPT=re.compile(r"\b(?:except|but|besides|apart|other than|only|until|when|while|first|last|end|beginning|then|sometimes|at times)\b")
SILENT=re.compile(r"\b(?:there (?:is|was|s) no (?:sound|audio)(?: at all)? (?:in|on) (?:the|this) (?:clip|video|recording)|(?:the|this) (?:clip|video|recording) (?:has (?:no (?:audio|sound))|(?:is|was) (?:completely |totally )?(?:silent|muted))|(?:the whole|the entire) (?:clip|video|recording) (?:is|was) silent)\b")
HEARD=re.compile(r"\b(?:i|you|we) (?:can |could )?(?:hear|heard) (?!(?:no|nothing|any|if|whether|what|himself)\b)[a-z]+\b")
GENERAL=re.compile(r"(?:(?:is|was) there (?:any )?(?:sounds?|noises?|audio)|(?:do|can|could|did) you hear (?:anything|any (?:sounds?|noises?)|sounds?|audio)|does (?:the|this) (?:clip|video|recording) have (?:any )?(?:audio|sound))(?: at all)?(?: (?:in|on|from) (?:the|this) (?:clip|video|recording))?")
NAMED=re.compile(r"(?:do|can|could|did) you hear (?:any |a |the )?([a-z]+(?: [a-z]+){0,3})")
CONTEXT=re.compile(r"\b(?:he|she|her|him|them|they|that|this|it|his|their|anything|something|what|which|how|much|over|as|at|or|not|anyone|anybody)\b")
YES=re.compile(r"^(?:yes|yeah|yep|definitely|absolutely)\b")
NO=re.compile(r"^(?:no|nope|not at all)\b")


def normalize(s):
    return " ".join(re.findall(r"[a-z0-9]+",s.lower()))


def predicate(q):
    if SCOPE.search(q):return None
    if GENERAL.fullmatch(q):return "sound"
    known=classify(q)
    if known:return known
    named=NAMED.fullmatch(q)
    if named and not CONTEXT.search(named[1]):return "named/"+named[1]
    return None


def check(history,question):
    target=predicate(normalize(question))
    if target is None:return None
    proofs=[]
    for i,(old,answer) in enumerate(history,1):
        a=normalize(answer);old=normalize(old);prior=predicate(old)
        if not a or UNCERTAIN.search(a):continue
        yes=bool(YES.search(a));no=bool(NO.search(a))
        if (SILENT.search(a) or (prior=="sound" and no)) and not EXCEPT.search(a):
            proofs.append(("no",i,"global_silence"))
        if prior==target and (yes or no) and not EXCEPT.search(a):
            proofs.append(("yes" if yes else "no",i,"same_predicate"))
        if target=="sound" and ((prior and yes) or HEARD.search(a)):
            proofs.append(("yes",i,"audible_event"))
    if not proofs or len({truth for truth,_,_ in proofs})>1:return None
    return dict(answer=proofs[0][0],facts=sorted({i for _,i,_ in proofs}),
                witnesses=[dict(turn=i,rule=why) for _,i,why in proofs])
