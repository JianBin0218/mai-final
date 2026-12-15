"""Check the primary outcomes from the offline browser, using only Python 3.10+.

This retrospective check sums the empirical bootstrap distribution exactly.
It does not train a reader, change a policy, or add independent observations.
Use --crossed to include the slower joint resampling of groups and writer fits.
"""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations_with_replacement, product
import json
from math import factorial, gcd, prod
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
# Units per fit and quartet, before multiplying by the number of fits and groups.
UNITS = {'transfer': 32, 'retention': 16, 'single': 64, 'timing': 32}


def polynomial(values):
    """Count all ordered n-draw sums from n integers. Include duplicates."""
    n = len(values)
    low = min(values)
    step = gcd(*(x - low for x in values)) or 1
    h = Counter((x - low) // step for x in values)
    p0 = h.pop(0)
    # q = p ** n. The coefficient of x**(j-1) in p q' = n p' q
    # determines q[j] from earlier terms. Undo the affine change at the end.
    terms = [(k, (n+1)*k, c) for k, c in sorted(h.items())]
    q = [p0 ** n]
    for j in range(1, n*max(h, default=0)+1):
        acc = 0
        for k, offset, c in terms:
            if k > j:
                break
            acc += (offset-j)*c*q[j-k]
        coeff, rem = divmod(acc, j*p0)
        assert rem == 0 and coeff >= 0
        q.append(coeff)
    assert sum(q) == n**n
    assert step*sum(i*c for i, c in enumerate(q)) == (sum(values)-low*n)*n**n
    return {low*n+i*step: c for i, c in enumerate(q) if c}


def distribution(rows, crossed):
    """Resample each quartet jointly across the common fit draw, never per cell."""
    n, f = len(rows), len(rows[0])
    assert all(len(r) == f for r in rows)
    if not crossed:
        return polynomial(list(map(sum, rows)))
    draws = Counter()
    for sample in combinations_with_replacement(range(f), f):
        multiplicity = factorial(f) // prod(factorial(v) for v in Counter(sample).values())
        values = tuple(sorted(sum(r[i] for i in sample) for r in rows))
        draws[values] += multiplicity
    assert sum(draws.values()) == f**f
    result = Counter()
    for values, mult in draws.items():
        for total, count in polynomial(values).items():
            result[total] += mult*count
    assert sum(result.values()) == n**n*f**f
    assert sum(x*c for x, c in result.items()) == sum(map(sum, rows))*n**n*f**f
    return result


def interval(counts):
    """Linear 2.5th and 97.5th percentiles over every equiprobable ordering."""
    n = sum(counts.values())
    pairs = sorted(counts.items())

    def value(index):
        for total, c in pairs:
            if index < c:
                return total
            index -= c
        raise AssertionError('Order statistic out of range')

    def percentile(k):
        j, rem = divmod(k*(n-1), 40)
        return value(j) + Fraction(rem, 40)*(value(j+1)-value(j)) if rem else Fraction(value(j))
    return percentile(1), percentile(39)


def self_test():
    # Fully enumerate tiny grids, including negative, tied and constant scores.
    for rows in ([[0]], [[-3, -3]]*2, [[-2, 0, 1], [0, 1, 4], [-3, 1, 2]],
                 [[5, 3], [-2, 0], [0, 3], [8, 1]]):
        n, f = len(rows), len(rows[0])
        for crossed in (False, True):
            fits = product(range(f), repeat=f) if crossed else [range(f)]
            counts = Counter(sum(rows[i][j] for i in g for j in fit)
                             for fit in fits for g in product(range(n), repeat=n))
            assert distribution(rows, crossed) == counts
            a = sorted(counts.elements())
            for k, q in zip((1, 39), interval(counts)):
                j, r = divmod(k*(len(a)-1), 40)
                assert q == Fraction((40-r)*a[j] + r*a[min(j+1, len(a)-1)], 40)
    assert interval({-1: 1, 1: 39}) == (Fraction(19, 20), 1)


def decode(raw):
    db = json.loads(re.search(rb'id="evidence" type="application/json">(.*?)</script>', raw, re.S)[1])
    assert not db['pilot'] and len(db['groups']) == 80
    assert db['seeds'] == [17, 23, 41, 53, 67, 79]
    assert {m: v['method'] for m, v in db['models'].items()} == {'qwen': 'rebind', 'dasheng': 'direct'}
    assert len({w for g in db['groups'] for w in g['wav']}) == 320
    # In order, the four questions concern A, B, C, D. The mixtures
    # are AC, AD, BC, BD. Verify that one segment stays unchanged.
    for g in db['groups']:
        (a, c), (_, d), (b, _), _ = g['segments']
        assert len(set(g['q'])) == len({a, b, c, d}) == 4
        assert g['segments'] == [[a, c], [a, d], [b, c], [b, d]]
    return db


def score_fit(old, early, direct, policy):
    # A mask stores 4 writing questions by 4 targets, one bit per yes.
    for masks in (old, early, direct):
        assert len(masks) == 4
        assert all(len(x) == 2 and all(0 <= z < 65536 for z in x) for x in masks)
    assert all(z == (z & 15)*0x1111 for x in direct for z in x)
    counts = Counter()
    for t in range(4):
        # Hold the other source fixed. Ask about t on its positive and negative clip.
        changed = 2 if t < 2 else 1
        for positive in range(4):
            if bool(positive & changed) != bool(t % 2):
                continue
            negative = positive ^ changed
            for order in range(2):
                def correct(stream, first):
                    k = first*4 + t
                    return ((stream[positive][order] >> k) & 1,
                            1 - ((stream[negative][order] >> k) & 1))
                current = correct(early if policy == 'rebind' else direct, t)
                counts['retention'] += all(current) - all(correct(old, t))
                for first in ((2, 3) if t < 2 else (0, 1)):
                    counts['matched'] += all(correct(old, first))
                    counts['current'] += all(current)
                    counts['single'] += sum(current)
                    counts['timing'] += all(correct(early, t)) - all(correct(early, first))
    counts['transfer'] = counts['current'] - counts['matched']
    return counts


def matrices(info):
    rows = {key: [] for key in (*UNITS, 'matched', 'current')}
    assert len(info['mask']) == 80
    for old, early, direct in info['mask']:
        assert (len(old), len(early), len(direct)) == (6, 6, 1)
        fits = [score_fit(x, y, direct[0], info['method']) for x, y in zip(old, early)]
        for name, table in rows.items():
            table.append([fit[name] for fit in fits])
    return rows



def report(raw, crossed):
    db = decode(raw)
    methods = {'groups': 80**80}
    if crossed:
        methods['crossed'] = 80**80 * 6**6
    out = {'explorer_sha256': sha256(raw).hexdigest(), 'ordered_draws': {k: str(v) for k,v in methods.items()},
           'models': {}, 'condition': 'familiar_seq', 'quartets': 80, 'fits': db['seeds']}
    for model, info in db['models'].items():
        policy = info['method']
        rows = matrices(info)
        result = {'method': policy, 'outcomes': {}}
        out['models'][model] = result
        for name, table in rows.items():
            units = 80*6*UNITS.get(name, 32)
            total = sum(map(sum, table))
            entry = {'total': total, 'units': units, 'mean': 100*total/units}
            result['outcomes'][name] = entry
            if name in ('matched', 'current'):
                ref = info['scores'][policy if name == 'current' else name]['redirect_pair'][0]
                assert abs(entry['mean']-ref) <= .00000501
                continue
            for label, n in methods.items():
                hist = distribution(table, label == 'crossed')
                assert sum(hist.values()) == n
                endpoints = [x*100/units for x in interval(hist)]
                lo = endpoints[0]
                # Timing is a separate same-file contrast, outside the conjunction.
                passed = {'transfer': lo > 0, 'retention': lo >= -5, 'single': lo > 50}
                entry[label] = {'ratio': [str(q) for q in endpoints], 'interval': list(map(float, endpoints))}
                if name in passed:
                    entry[label]['passed'] = passed[name]
        result['decision'] = {label: all(result['outcomes'][key][label]['passed']
                                         for key in ('transfer', 'retention', 'single')) for label in methods}
    return out


def main():
    if not __debug__:
        raise SystemExit('Run Python with assertions enabled.')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--crossed', action='store_true', help='also resample the six writer fits (several minutes)')
    p.add_argument('--json', action='store_true', help='write the full result to standard output')
    args = p.parse_args()
    self_test()
    path = HERE/'explorer.html'
    if not path.exists():
        path = HERE.parent/'explorer.html'
    result = report(path.read_bytes(), args.crossed)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
        return
    print('Exact empirical bootstrap on 80 primary source quartets. Percentages or percentage points.')
    for model, record in result['models'].items():
        rows = record['outcomes']
        print(f"{model} ({record['method']})   matched {rows['matched']['mean']:.2f}% -> current {rows['current']['mean']:.2f}%")
        for metric in UNITS:
            row = rows[metric]
            print(f"  {metric:10s} {row['mean']:+7.2f}", end='')
            for label in record['decision']:
                lo, hi = row[label]['interval']
                print(f'   {label} [{lo:.2f}, {hi:.2f}]', end='')
            print()
        for label, passed in record['decision'].items():
            print(f"  {label}   {'PASS' if passed else 'FAIL'} for transfer, retention and single together")
    print('Timing compares Rebind with Early on the same record. It is outside the joint decision.')


if __name__ == '__main__':
    main()
