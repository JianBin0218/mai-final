"""Available-history-only decision rules shared by independent natural-dialogue sessions."""
import re
import sys
from pathlib import Path
from intake import OUT
sys.path.insert(0,str((OUT.parent/"topic_tracker").resolve()))
from tracker import Tracker, inverted


def words(s):
    return " ".join(re.findall(r"[a-z0-9']+", s.casefold().replace("’","'")))


def bit(s):
    q=words(s)
    if re.match(r"^(?:yes|yeah|yep|yup|correct|absolutely)\b",q):return 1
    if re.match(r"^(?:no|nope|nah|not at all)\b",q):return 0
    return None


def binary(s):
    q=words(s)
    if re.search(r"\b(?:tell|say|describe|explain|know|hear|see|guess|identify) (?:me )?(?:what|why|where|who|which|when|how)\b",q):
        return False
    if re.search(r"\bor\b",q) and not re.search(r"\bor (?:not|anything|anyone|anybody|something|whatever)\b",q):
        return False
    return bool(re.match(r"^(?:and |so |then |also )?(?:is|was|were|are|has|have|had|can|could|would|did|does|do|will|should|isn't|wasn't|aren't|doesn't|didn't)\b",q) or re.search(r"\b(?:right|correct|is that it)$",q))


def discourse(history, q):
    state=Tracker()
    for old,ans in history:
        b=bit(ans)
        state.observe(old, bool(b))
        # An open reply is not evidence of a negative answer for answer-relative references.
        if b is None:state.answers[-1]=None
    return state.resolve(q)


def decide(arm,history,q,router,margin,seed,policy,settings):
    if arm=="listen" or not history:
        return dict(action="read",ref=0,fact=0,query=q)
    if arm in ("frozen","topic"):
        full,index,_,neg,fired,_=discourse(history,q)
        ref=index+1 if index is not None else 0
        if arm=="topic" and fired and index is not None:
            original,reply=history[index]
            oldbit=bit(reply)
            if binary(q) and oldbit is not None and binary(original):
                value=oldbit^int(neg)^int(inverted(original))
                return dict(action="reuse",ref=ref,fact=ref,reply=("Yes" if value else "No"))
            if not binary(q) and not binary(original) and neg==inverted(original):
                return dict(action="reuse",ref=ref,fact=ref,reply=reply)
        source,opening=history[0]
        m=margin if arm=="frozen" else router.fit["scale"][str(seed)]*(1 if bit(opening)==1 else -1)
        if binary(source) and binary(q) and (arm=="frozen" or bit(opening) is not None):
            branch=router.decide(source,full,m,seed)[0]
            if branch!="audio":
                value=(m>0)^(branch=="opposite")
                return dict(action="reuse",ref=ref or 1,fact=1,reply=("Yes" if value else "No"))
        return dict(action="read",ref=ref,fact=0,query=full)
    if arm!="fact":raise ValueError(arm)
    observed=policy.assess(history,q)
    decision=fact_action(observed,settings,q)
    if decision["action"]=="reuse":
        reply=policy.answer([history[i-1] for i in decision["facts"]],q)
        decision["reply"]=reply
    elif decision["action"]=="clarify":
        decision["reply"]="Which sound or person are you referring to?"
    else:decision["query"]=q
    return decision


def fact_action(obs,cfg,q):
    choices=obs["candidates"]
    if not choices:return dict(action="read",ref=0,fact=0)
    def score(c):
        return c["support"] - cfg["mask_weight"]*c["masked"] + cfg["rank_weight"]*c["rank"] - (len(c["facts"])-1)*cfg["joint_penalty"]
    best=max(choices,key=score)
    ranking=sorted(obs["ranking"],reverse=True)
    if score(best)>=cfg["reuse_threshold"]:
        return dict(action="reuse",ref=best["ref"],fact=best["ref"],facts=best["facts"])
    deictic=bool(re.search(r"\b(it|that|they|them|this one|the other|those|which one)\b",words(q)))
    if deictic and len(ranking)>1 and obs["ambiguous"]>=cfg["clarify_threshold"] and ranking[0]-ranking[1]<=cfg["rank_gap"]:
        return dict(action="clarify",ref=0,fact=0)
    return dict(action="read",ref=obs["ref"] if ranking[0]>=cfg["topic_threshold"] else 0,fact=0)

