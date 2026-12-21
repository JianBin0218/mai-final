"""An exact decision from the target score and a prefix of the reference scores."""
import math


def decide(target,observed,n=31,k=24):
    """Return None while both outcomes are possible. Ties favor no."""
    size=len(observed)
    if not (0<=size<=n and 1<=k<=n):raise ValueError('Invalid reference counts.')
    if not math.isfinite(target) or not all(map(math.isfinite,observed)):
        raise ValueError('A score is not finite.')
    lower=sum(int(x<target) for x in observed)
    high=size-lower
    remaining=n-size
    if lower<k<=lower+remaining:return None
    return dict(answer='yes' if lower>=k else 'no',strictly_lower=lower,at_least_target=high,
                reference_reads=size,skipped=remaining,
                tail_fraction_bounds=[(1+high)/(n+1),(1+high+remaining)/(n+1)])


def verify(rows,n=31,k=24):
    """Validate the shortest decisive prefix in a worker response."""
    target=rows[0]['yes_margin']
    observed=[r['yes_margin'] for r in rows[1:]]
    decision=decide(target,observed,n,k)
    if decision is None or decide(target,observed[:-1],n,k) is not None:
        raise ValueError('Expected a minimal decisive prefix.')
    return decision
