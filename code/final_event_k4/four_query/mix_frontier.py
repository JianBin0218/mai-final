"""Compare a single selected operating point to all fixed training mixtures.

The linear upper bound uses a development-only penalty. The empirical best
convex combination of held-out means is displayed only to check tightness.
"""
from fractions import Fraction as F
from itertools import combinations
import json
from pathlib import Path


def lines(grid):
    """Input and output values are in percentage points."""
    p0 = F(str(grid[0]["M"]))
    assert grid[0]["k"]==0
    return [(r["k"],F(str(r["M"]))-p0+5,F(str(r["P"]))) for r in grid]


def envelope(grid):
    """Exact primal and dual on a finite point set, with a known feasible arm."""
    points=lines(grid)
    feasible=[(p,k,k,F(1)) for k,a,p in points if a>=0]
    penalties={F(0)}
    for (k,a,p),(j,b,q) in combinations(points,2):
        if a!=b:
            cross=(p-q)/(b-a)
            if cross>=0:
                penalties.add(cross)
        if a*b<0:
            w=b/(b-a)
            assert 0<w<1 and w*a+(1-w)*b==0
            feasible.append((w*p+(1-w)*q,k,j,w))
    value,k,j,w=max(feasible)
    bound,penalty=min((max(p+l*a for _,a,p in points),l) for l in penalties)
    assert value==bound
    return dict(P=round(float(value),10), left=k, right=j, left_weight=str(w),
                penalty=str(penalty))


def locked_penalty(m, choice):
    return dict(model=m,grid=choice["grid"],development=envelope(choice["grid"]))


def check(m, choice, stats, estimates, roles, contrast):
    pilot=locked_penalty(m,choice)
    lam=float(F(pilot["development"]["penalty"]))
    assert lam>=0
    grid=[dict(k=k,M=estimates[r]["M"]["mean"],P=estimates[r]["P"]["mean"])
          for k,r in roles]
    empirical=envelope(grid)
    base=stats[roles[0][1]]["M"]
    fixed=stats["fixed"]["P"]
    cells={}
    for k,r in roles:
        rhs=stats[r]["P"]+lam*(stats[r]["M"]-base+.05)
        cells[r]=contrast(fixed,rhs)
    lower={key:min(c[key][0] for c in cells.values()) for key in ("groups","independent")}
    fixed_p=estimates["fixed"]["P"]["mean"]
    gap=min(c["mean"] for c in cells.values())
    assert gap<=fixed_p-empirical["P"]+1e-7
    return dict(development=pilot["development"],by_arm=cells,lower=lower,gap=gap,
                above_zero=bool(min(lower.values())>0),above_five=bool(min(lower.values())>5),
                test_diagnostic=empirical,fixed_P=fixed_p)


def self_test():
    # A tie, a dominated point and a strict mixture. Nonnegative slack
    # means paired original accuracy is at least 75 percent.
    g=[dict(k=0,M=80,P=10),dict(k=1,M=70,P=50),dict(k=2,M=77,P=2)]
    e=envelope(g)
    assert e["P"]==30 and e["penalty"]=="4" and e["left_weight"]=="1/2"
    g.append(dict(k=3,M=75,P=30))
    assert envelope(g)["P"]==30
    g.append(dict(k=4,M=85,P=65))
    assert envelope(g)["penalty"]=="0" and envelope(g)["P"]==65


if __name__=="__main__":
    self_test()
    p=Path("final_event_k4/four_query/evidence/mix")
    for f in sorted(p.glob("*-choice.json")):
        row=json.loads(f.read_bytes())
        print(row["model"],locked_penalty(row["model"],row)["development"])
