"""A binary question on a progressive file, reading the second half only on demand."""
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent
LENGTH={'qwen':32768,'dasheng':28672}
PLAN=ROOT/'suffix_plan.json'


def cutoff(model):
    with PLAN.open() as stream:
        v=json.load(stream)
    p=float(v['models'][model]['threshold'])
    if not (math.isfinite(p) and p>=0 and v['lengths'][model]==LENGTH[model]):
        raise ValueError('Invalid threshold or packet size.')
    return p


def fetch(gap,threshold):
    return gap<threshold


def decision(scores,order):
    a,b=map(float,scores)
    gap=abs(a-b)
    if not math.isfinite(gap) or order not in (0,1):
        raise ValueError('Expected two finite scores in a known order.')
    return dict(scores=[a,b],gap=gap,answer='yes' if int(b>a)==order else 'no')


def serve(source,score,size,threshold,order):
    """Read from a fresh stream. score(bytes) evaluates one fixed question and layout."""
    if size not in LENGTH.values() or not (math.isfinite(threshold) and threshold>=0):
        raise ValueError('Unknown format or invalid cutoff.')
    def block():
        chunk=source.read(size//2)
        if len(chunk)!=size//2:
            raise ValueError('The requested half is incomplete.')
        return chunk
    header=block()
    first=decision(score(header),order)
    more=fetch(first['gap'],threshold)
    raw=header+block() if more else header
    result=decision(score(raw),order) if more else first
    return dict(first=first,result=result,threshold=threshold,request_suffix=more,bytes_read=len(raw),
                evaluations=1+int(more),sha256_read=hashlib.sha256(raw).hexdigest())
