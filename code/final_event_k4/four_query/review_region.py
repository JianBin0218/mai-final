"""Sharp limits on recovery with cue-invariant earlier answers.

The analytical calculation uses only Python's standard library. All integers
and rationals are exact. The optional --complete argument checks published
estimates against the region. This is a set of possible population behaviors
under mixtures of deterministic responses, not a sampling interval.
"""
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
import json
import sys


def interval(m,p,s,unit=1):
    """Fix M, P and the signed direction S. Return the sharp range of J = G_I."""
    residual=unit+m-2*p
    return max(-p,m-unit),min(m,unit-p-abs(s),residual,residual/2)


def summarize(bits):
    """One ordered pair of grids, fixing the earlier source and the option layout.

    Order of the two targets is true/false on file 0, false/true on file 1.
    Each earlier row has truth 1 or 0 on BOTH recordings. The first cue index
    denotes a write with the target question. Its four decisions are separate
    from the eight earlier decisions.
    """
    def y(i,q,w):
        return bits[6*i+3*q+w]
    def paired(q,w):
        return int(all(y(i,q,w)==(i==q) for i in range(2)))
    def direction(i):
        a=[y(i,q,w)==(w==1) for w in (1,2) for q in (0,1)]
        return int(all(a))-int(not any(a))
    t=[paired(q,0) for q in (0,1)]
    e=[F(paired(q,1)+paired(q,2),2) for q in (0,1)]
    i=[all(y(k,q,1)==y(k,q,2) for k in (0,1)) for q in (0,1)]
    return (F(sum(t),2),F(sum(e),2),F(direction(0)+direction(1),2),
            F(sum((t[q]-e[q])*i[q] for q in (0,1)),2))


# Each row gives coefficients for M, P, S, J and the right side of a <= inequality.
PLANES=(
    (-1,0,0,0,0),(1,0,0,0,1),(0,-1,0,0,0),
    (0,1,1,0,1),(0,1,-1,0,1),                        # P + |S| <= 1
    (0,-1,0,-1,0),(1,0,0,-1,1),                       # J >= max(-P, M-1)
    (-1,0,0,1,0),(0,1,1,1,1),(0,1,-1,1,1),           # J <= min(M, 1-P-|S|)
    (-1,2,0,1,1),(-1,2,0,2,1),                        # 2P + J + max(J,0) <= 1+M
)


def feasible(point):
    return all(sum(a*b for a,b in zip(point,row[:4],strict=True))<=row[-1] for row in PLANES)


def construct(m,p,s,j):
    """Explicit mixture realizing every feasible point in Appendix B."""
    m,p,s,j=map(F,(m,p,s,j))
    assert feasible((m,p,s,j))
    d,v=max(-j,F(0)),max(j,F(0))
    h=min(m-v,p-d)
    b,c=m-v-h,2*(p-d-h)
    a=1-d-v-h-b-c
    assert a==min(1-m-d,1+m-2*p+d-2*v)
    reach=a+b+c/2
    assert reach==1-p-v and abs(s)<=reach
    weights={(0,1,0,-1):d,(1,0,0,1):v,(1,1,0,0):h}
    for sign in (-1,1):
        q=(1+sign*s/reach)/2 if reach else F(1,2)
        weights[0,0,sign,0]=a*q
        weights[1,0,sign,0]=b*q
        weights[0,F(1,2),F(sign,2),0]=c*q
    assert sum(weights.values())==1 and min(weights.values())>=0
    assert all(x==sum(k[i]*w for k,w in weights.items()) for i,x in enumerate((m,p,s,j)))
    return weights


def corner(four):
    """Unique intersection of the four boundary hyperplanes, if nonsingular."""
    mat=[list(map(F,r)) for r in four]
    for j in range(4):
        pivot=next((i for i in range(j,4) if mat[i][j]),None)
        if pivot is None:
            return None
        mat[pivot],mat[j]=mat[j],mat[pivot]
        row=mat[j]=[v/mat[j][j] for v in mat[j]]
        for i in range(4):
            if i!=j:
                mat[i]=[v-mat[i][j]*w for v,w in zip(mat[i],row,strict=True)]
    return tuple(row[-1] for row in mat)


def prove():
    # Necessity. Enumerate all binary output patterns without a decoder assumption.
    realizable={}
    for x in product((0,1),repeat=12):
        v=summarize(x)
        realizable.setdefault(v,x)
    assert len(realizable)==48 and all(feasible(v) for v in realizable)
    for m,p,s,j in realizable:
        lower,upper=interval(m,p,s)
        assert lower<=j<=upper and lower<=0
    # Sufficiency. The inequalities bound all four variables, so their bounded
    # intersection is the convex hull of the feasible rank-four intersections.
    candidates={v for planes in combinations(PLANES,4) if (v:=corner(planes)) is not None}
    vertices={v for v in candidates if feasible(v)}
    expected={(m,0,s,0) for m in (0,1) for s in (-1,1)}
    expected.update((0,F(1,2),F(s,2),0) for s in (-1,1))
    expected.update({(0,1,0,-1),(1,0,0,1),(1,1,0,0)})
    assert vertices==expected<=realizable.keys()
    for v in realizable:
        assert construct(*v).keys()==vertices
    # Cross-check the explicit construction at both sharp limits and the
    # midpoint on a rational grid, including asymmetric mixtures of F and R.
    tested=0
    for M,P,S in product(range(15),range(15),range(-14,15)):
        if P+abs(S)>14:
            continue
        m,p,s=F(M,14),F(P,14),F(S,14)
        lower,upper=interval(m,p,s)
        assert lower<=upper
        for j in {lower,upper,(lower+upper)/2}:
            assert construct(m,p,s,j).keys()==vertices
            tested+=1
    print(tested,"feasible points reconstructed as mixtures of the nine vertices.")
    # The lower endpoint never excludes zero on its positive side. In particular
    # even with NO full directional grids one can keep M,P,S fixed and move J
    # from zero to one. On both files switch which target is predicted positive.
    invariant=(1,0,0, 0,0,0, 0,0,0, 1,0,0)
    varying=(1,1,0, 0,0,1, 0,1,0, 1,0,1)
    for bits,j in ((invariant,1),(varying,0)):
        assert summarize(bits)==(1,0,0,j)
        for i in (0,1):
            a=bits[6*i:6*i+6]
            assert a[1:3]+a[4:6] not in ((1,0,1,0),(0,1,0,1))
    print("4096 assignments, 48 distinct summaries, 495 plane sets, 9 feasible vertices. Exact rational checks passed.")
    for v in sorted(vertices):
        print(" ".join(map(str,v)),"".join(map(str,realizable[v])))


def link():
    """Match the exact proof's orientation and units to the quartet code."""
    import numpy as np
    from review_cues import gain
    bits=list(product((0,1),repeat=12))
    y=np.array(bits,dtype=bool).reshape(-1,2,2,3)
    # Reverse the two earlier cues when the earlier source is replaced.
    other=y[..., [0,2,1]]
    z=np.empty((len(y),1,4,4,3,2),dtype=bool)
    for layout in (0,1):
        z[:,0,:2,2:,:,layout]=y
        z[:,0,2:,2:,:,layout]=other
        z[:,0,::2,:2,:,layout]=y
        z[:,0,1::2,:2,:,layout]=other
    stats=gain(z)
    observed=np.stack([stats[k][:,0] for k in ("M","P","S","gain_I")],axis=1)
    expected=np.array([summarize(t) for t in bits],dtype=float)
    assert np.array_equal(observed,expected)
    print("Every rational case agrees with the quartet estimator in both slot orders.")


def check():
    root=Path(__file__).resolve().parent/"evidence/review"
    body=json.loads((root/"controlled.json").read_bytes())
    n=0
    for cohort,run in body["splits"].items():
        for reader,d in run["models"].items():
            for choice in ("all","nonpilot"):
                for k,c in d[choice].items():
                    rows=[[c[key]["mean"],*c[key]["by_seed"]] for key in ("M","P","S","gain_I")]
                    for ix,(m,p,s,j) in enumerate(zip(*rows,strict=True)):
                        lo,hi=interval(m,p,s,100)
                        assert 0<=m<=100 and p>=0 and p+abs(s)<=100+1e-8
                        assert lo-1.e-8<=j<=hi+1.e-8 and lo<=1.e-8
                        if ix==0 and choice=="all" and k=="cued":
                            print(cohort,reader,k,"range [%.4f, %.4f], observed %.4f pp"%(lo,hi,j))
                        n+=1
    print(n,"controlled means and individual-fit summaries lie in the sharp region.")


if __name__=="__main__":
    assert __debug__ and sys.argv[1:] in ([],["--complete"])
    prove()
    if len(sys.argv)>1:
        link()
        check()
