"""Exact finite checks of the sharp five-coordinate identification region.

This script needs only Python 3.10+. Each point is ordered (M,P,S,D,J).
D is invariant failure mass. J is the signed gain on invariant trials.
"""
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
import json
import sys

from review_region import summarize, feasible as old_region

ROOT = Path("final_event_k4/four_query/evidence/mix")
# Coefficients of M, P, S, D, J, followed by the RHS of each <= inequality.
FACETS = (
    (-1,0,0,0,0,0), (1,0,0,0,0,1), (0,-1,0,0,0,0), (0,0,0,-1,0,0),
    (0,1,1,1,0,1), (0,1,-1,1,0,1),
    (0,-1,0,0,-1,0), (1,0,0,1,-1,1),
    (0,0,0,-1,1,0), (-1,0,0,0,1,0), (-1,2,0,1,1,1),
)


def bounds(m,p,d):
    return max(-p,m+d-1), min(d,m,1+m-2*p-d)


def contains(point):
    return all(sum(a*b for a,b in zip(point,row[:-1],strict=True))<=row[-1] for row in FACETS)


def stats(bits):
    m,p,s,j = summarize(bits)
    # Current, earlier-true and earlier-false decisions per target.
    # Each 6-bit block is one recording, first with truths Y,N then N,Y.
    data = [bits[6*r+3*t:6*r+3*t+3] for r,t in product(range(2), repeat=2)]
    d = q = 0
    for t in range(2):
        if all(data[r*2+t][1]==data[r*2+t][2] for r in range(2)):
            if all(data[r*2+t][1]==int(r==t) for r in range(2)):
                q += F(1,2)
            else:
                d += F(1,2)
    assert max(-q,m+d-1)<=j<=min(d,m-q)
    return m,p,s,d,j


def construct(point,available):
    m,p,s,d,j = map(F,point)
    assert contains(point)
    q = max(F(0),2*p+d-1,-j)
    h = q+d
    assert q<=min(p,m-j) and 0<=q+j<=h and 0<=m-q-j<=1-h
    inside = (q+j)/h if h else F(0)
    outside = (m-q-j)/(1-h) if h<1 else F(0)
    reach = 1-p-d
    mixture = {}
    def add(mass,rate,p0,s0,d0,inv):
        assert mass>=0 and 0<=rate<=1
        for current,portion in [(0,1-rate),(1,rate)]:
            vertex = (current,p0,s0,d0,(current-p0) if inv else 0)
            assert vertex in available
            mixture[vertex] = mixture.get(vertex,F(0))+portion*mass
    add(d,inside,0,0,1,True)
    add(q,inside,1,0,0,True)
    for sign in (-1,1):
        fraction = (1+sign*s/reach)/2 if reach else F(1,2)
        add(2*(p-q)*fraction,outside,F(1,2),F(sign,2),0,False)
        add((1-d+q-2*p)*fraction,outside,0,sign,0,False)
    assert sum(mixture.values())==1 and min(mixture.values())>=0
    assert all(x==sum(k[i]*w for k,w in mixture.items()) for i,x in enumerate(point))


def solve(rows):
    a=[list(map(F,row)) for row in rows]
    for col in range(5):
        pivot=next((i for i in range(col,5) if a[i][col]),None)
        if pivot is None:
            return None
        a[col],a[pivot] = a[pivot],a[col]
        scale=a[col][col]
        a[col]=[x/scale for x in a[col]]
        for i in range(5):
            if i!=col:
                a[i]=[x-a[i][col]*y for x,y in zip(a[i],a[col])]
    return tuple(r[-1] for r in a)


def witness(rows):
    # Every current answer is correct. Rows are the two earlier cues.
    bit=lambda r,w,t: int(rows[r][w][t]=="Y")
    bits=tuple(value for r,t in product(range(2),repeat=2)
               for value in (int(r==t),bit(r,0,t),bit(r,1,t)))
    m,p,s,d,j=stats(bits)
    out=dict(M=m,P=p,S=s,D=d,J=j)
    signs=[]
    for r in range(2):
        tests=[bit(r,w,t)==1-w for w,t in product(range(2),repeat=2)]
        signs.append(int(all(tests))-int(not any(tests)))
    out.update(f=F(signs.count(1),2),r=F(signs.count(-1),2),u=int(set(signs)=={-1,1}))
    counts={k:0 for k in ("follows","opposes","wrong_flip","single","yes","repeat","C")}
    for w in range(2):
        a,b=rows[0][w],rows[1][w]
        c0,c1=a[0]==a[1],b[0]==b[1]
        counts["C"]+=2-c0-c1+int(c0 and c1 and a!=b)
        for t in range(2):
            x,y=bit(0,w,t),bit(1,w,t)
            counts["follows"]+=int(x==y==1-w)
            counts["opposes"]+=int(x==y==w)
            counts["wrong_flip"]+=int(x==t and y!=t)
            counts["single"]+=(x!=t)+(y==t)
            counts["yes"]+=x+y
            counts["repeat"]+=(x==1-w)+(y==1-w)
    for k,v in counts.items():
        out[k]=F(v,8 if k in ("single","yes","repeat") else 4)
    assert p+out["follows"]+out["opposes"]+out["wrong_flip"]==1
    return dict(rows=rows,stats={k:str(F(v)) for k,v in out.items()})


def verify():
    available = {stats(x) for x in product((0,1), repeat=12)}
    assert all(contains(x) for x in available)
    assert len({(m,p,s,j) for m,p,s,d,j in available})==48
    vertices={v for rows in combinations(FACETS,5) if (v:=solve(rows)) and contains(v)}
    assert vertices and vertices<=available
    # Convex hull equality. Check the constructive proof and both endpoints
    # on all deterministic tuples, vertices and pairwise vertex midpoints.
    checks=set(available)
    for a,b in combinations(vertices,2):
        checks.add(tuple((x+y)/2 for x,y in zip(a,b)))
    for v in sorted(checks):
        m,p,s,d,j=v
        construct(v,available)
        assert old_region((m,p,s,j))
        lo,hi=bounds(m,p,d)
        assert lo<=j<=hi and ((lo>0)==(m+d>1))
        for end in (lo,hi):
            construct((m,p,s,d,end),available)
    a=witness([["YY","YY"],["YN","YN"]])
    b=witness([["YY","NY"],["YN","YY"]])
    for key,value in a["stats"].items():
        if key not in ("D","J"):
            assert b["stats"][key]==value
    for k in ("D","J"):
        assert (a["stats"][k],b["stats"][k])==("1","0")
    assert a["stats"]["C"]=="1/2" and a["stats"]["wrong_flip"]=="1/2"
    assert a["stats"]["follows"]==a["stats"]["opposes"]=="1/4"
    return dict(patterns=4096,summaries=len(available),original_summaries=48,
                construction_checks=len(checks),planes=len(FACETS),
                vertices=[[str(x) for x in v] for v in sorted(vertices)],A=a,B=b)


if __name__=="__main__":
    data=verify()
    path=ROOT/"theory.json"
    if "save" in sys.argv and not path.exists():
        path.write_text(json.dumps(data,sort_keys=True,indent=2)+"\n")
    if path.exists():
        assert json.loads(path.read_bytes())==data
    print("checked",data["patterns"],"assignments,",data["summaries"],"summaries,",
          len(data["vertices"]),"vertices,",data["construction_checks"],"construction checks")
