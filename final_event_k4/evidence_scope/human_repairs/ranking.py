"""Check if the frozen ambiguity score ranks actual clarification requests above missing-evidence cases."""
from collections import defaultdict
import numpy as np
from repairs import HERE, read, fixed, sha


def auc(positive,negative):
    delta=positive[:,None]-negative[None,:]
    return float(((delta>0)+.5*(delta==0)).mean())


def summarize():
    runs=read(HERE/"decisions.json")
    rows=[r for r in runs["rows"] if r["group"] in ("request","unknown_evidence")]
    groups=defaultdict(list)
    for r in rows:groups[r["key"].split("-")[0]].append(r)
    positive_videos=[v for v,rs in groups.items() if any(r["group"]=="request" for r in rs)]
    negative_videos=[v for v,rs in groups.items() if any(r["group"]=="unknown_evidence" for r in rs)]
    assert not set(positive_videos)&set(negative_videos)
    values=[np.array([r["ambiguity"] for r in rows if r["group"]==k]) for k in ("request","unknown_evidence")]
    score=auc(*values)
    cluster=[[[r["ambiguity"] for r in groups[v]] for v in vv] for vv in (positive_videos,negative_videos)]
    rng=np.random.default_rng(2026);draws=[]
    for _ in range(10000):
        samples=[np.concatenate([c[i] for i in rng.integers(0,len(c),len(c))]) for c in cluster]
        draws.append(auc(*samples))
    lo,hi=np.quantile(draws,[.025,.975])
    obj=dict(input_sha=sha(HERE/"decisions.json"),positives=len(values[0]),negative_controls=len(values[1]),
             positive_videos=len(positive_videos),negative_videos=len(negative_videos),auc=score,lo=float(lo),hi=float(hi))
    fixed(HERE/"ranking.json",obj);print(obj)


if __name__=="__main__":summarize()
