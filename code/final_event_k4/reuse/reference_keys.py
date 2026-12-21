"""Exact sensitivity to using one human answer per prompt on the 328 questions."""
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np

from worker import A
from design import MODELS, SEEDS, read, save, sha
from open_report import normalized
from reply_data import cohorts, references
from reply_report import records, tag, STEPS


CONTROLS = ('matched', 'text', 'swap_adaptive', 'full')
OTHERS = ('frame', 'opus')


def choices(answers):
    """The three positions retain their multiplicity for the expected-vote score."""
    assert len(answers) == 3 and all(answers)
    freq = Counter(answers)
    return [freq[r] == max(freq.values()) for r in answers]


def outcomes(texts, refs):
    """Return hit counts per question, reference and fit in units of one of four writes."""
    v = np.asarray([normalized(e['text']) for e in texts])
    assert v.size in (1, 24)
    predictions = np.broadcast_to(v.reshape((-1, 4) if v.size == 24 else (1,1)), (6, 4))
    targets = np.asarray([normalized(r) for r in refs])
    hits = predictions[None, :, :] == targets[:, None, None]
    return hits.any(0).sum(1), hits.sum(2)


def load(m, lock):
    clips, swap = cohorts()
    gold = references()
    keys = sorted(k for k in clips if k[0] in 'fw' and k < swap[k])
    groups = [(k,swap[k]) for k in keys]
    assert len(groups) == 82 and len(set(sum(groups,()))) == 164
    assert all(swap[v] == k and k[0] == v[0] for k,v in groups)
    stores = [records(m, phase, lock) for phase in STEPS]
    file = A/m/'reply_results.json'
    assert read(A/'reply_decision.json')['models'][m] == sha(file)
    report = read(file)
    assert report['plan'] == lock
    for phase in STEPS:
        assert report['source'][phase] == sha(A/m/f'reply_{phase}'/'complete.json')
    labels, ids = [], []
    data = {k:[] for k in ('adaptive',) + CONTROLS + OTHERS}
    for pair in groups:
        for key in pair:
            raw = {k:v for group in stores for k,v in group[key]['outputs'].items()}
            for j in range(2):
                ids.append((key,j))
                refs = [normalized(t) for t in gold[key][j]]
                labels.append(refs)
                for name, rows in data.items():
                    rows.append(outcomes(raw[name][j::2], refs))
    counts = {}
    for name, rows in data.items():
        accepted, by_answer = zip(*rows,strict=True)
        counts[name] = (np.stack(accepted),np.stack(by_answer))
    return report['conditions']['primary'], ids, labels, counts


def draws(config):
    def sample(key, n):
        return np.random.default_rng(config[key]).multinomial(n, np.ones(n)/n, config['n'])
    assert config['n'] == 20000 and len(SEEDS) == 6
    return sample('groups', 82), sample('seeds', 6)


def interval(samples, denom):
    return (np.quantile(samples, [.025,.975]) * (100/denom)).tolist()


def fixed(values, groups, fits, units=4):
    n, nfits = values.shape
    assert n == 4*groups.shape[1] and fits.shape == (len(groups),nfits)
    denom = n*nfits*units
    by_fit = groups @ values.reshape(-1,4,nfits).sum(1)
    return dict(mean=100*int(values.sum())/denom,
                groups=interval(by_fit.sum(1),denom),
                crossed=interval((by_fit*fits).sum(1),denom))


def optimize(values, mask, groups, fits):
    """Construct fixed least/greatest keys and enclose their crossed quantiles."""
    n, nkeys, nfits = values.shape
    assert n == 4*groups.shape[1] and mask.shape == (n, nkeys) and mask.any(1).all()
    assert values.dtype == np.int64 and mask.dtype == np.bool_
    assert np.abs(values).max() <= 4 and (fits>=0).all() and (groups>=0).all()
    assert np.all(fits.sum(1)==nfits) and np.all(groups.sum(1)==n//4)
    # Contract over distinct fit multisets. A single contraction suffices for
    # deterministic systems because every fit column then agrees.
    same = (values == values[:,:,:1]).all()
    if same:
        patterns, which = np.ones((1,nfits),np.int64), np.zeros(len(groups),np.int64)
    else:
        patterns, which = np.unique(fits, axis=0, return_inverse=True)
        which = which.reshape(-1)
    weighted = values @ patterns.T
    mean = values.sum(2)
    denom = 4*n*nfits
    active = np.where(mask,mean,-4*nfits-1).max(1) > np.where(mask,mean,4*nfits+1).min(1)
    result = dict(variable=int(active.sum()))
    for side, sign in [('minimum',1),('maximum',-1)]:
        # Valid signed counts never exceed 4*nfits.
        omit = 4*nfits + 1
        index = np.where(mask,sign*mean,omit).argmin(1)
        picked = values[np.arange(n),index]
        ref = fixed(picked,groups,fits)
        row_values = sign*np.where(mask[:,:,None],sign*weighted,omit).min(1)
        by_group = row_values.reshape(n//4,4,-1).sum(1)
        bound = (groups * by_group.T[which]).sum(1)
        static = (groups @ picked.reshape(-1,4,nfits).sum(1)*fits).sum(1)
        assert np.all(sign*bound <= sign*static)
        if same: assert np.array_equal(bound,static)
        result[side] = dict(**ref, key=''.join(str(k) for k in index),
                            crossed_bound=interval(bound,denom), equal_draws=int((bound==static).sum()))
    return result


def verdict(name, worst):
    assert name in CONTROLS
    passes = (lambda v:v>=-5) if name=='full' else (lambda v:v>0)
    # A lower bound can certify all keys. Only an explicit fixed key can refute.
    if passes(worst['crossed_bound'][0]):
        x = 'all'
    elif not passes(worst['crossed'][0]):
        x = 'counterexample'
    else:
        x = 'undetermined'
    return dict(groups='all' if passes(worst['groups'][0]) else 'counterexample',crossed=x)


def check(out, prior):
    for part in ('mean','groups','crossed'):
        np.testing.assert_allclose(out[part], prior[part], atol=1e-9, rtol=0)


def analyze(m, lock, groups, fits):
    ref, ids, labels, data = load(m,lock)
    size = len(ids)
    most = np.array([choices(s) for s in labels])
    anything = np.ones_like(most)
    assert size == 328 and most.shape == (size,3)
    count = Counter(len(set(s)) for s in labels)
    result = {}
    for name in CONTROLS + OTHERS:
        any_diff = data['adaptive'][0] - data[name][0]
        diffs = data['adaptive'][1] - data[name][1]
        original = fixed(any_diff,groups,fits)
        votes = fixed(diffs.sum(1),groups,fits,units=12)
        expected = ref['contrasts']['adaptive-'+name]
        check(original,expected['any'])
        check(votes,expected['votes'])
        row = dict(any=original, votes=votes)
        for key, allow in [('majority',most),('submitted',anything)]:
            out = optimize(diffs, allow, groups, fits)
            if name in CONTROLS:
                out['decision'] = verdict(name,out['minimum'])
            row[key] = out
        assert row['submitted']['minimum']['mean'] <= row['majority']['minimum']['mean']
        assert row['submitted']['maximum']['mean'] >= row['majority']['maximum']['mean']
        result[name] = row
    return dict(order=ids,distinct_counts={str(i):count[i] for i in range(1,4)},
                contrasts=result, report=sha(A/m/'reply_results.json'))


def main():
    assert __debug__ and os.sched_getaffinity(0) <= set(range(4))
    lock = tag()
    config = read(A/'reply_plan.json')['bootstrap']
    groups, fits = draws(config)
    out = {m:analyze(m,lock,groups,fits) for m in MODELS}
    assert out['qwen']['order'] == out['dasheng']['order']
    assert out['qwen']['distinct_counts'] == out['dasheng']['distinct_counts']
    print(out['qwen']['distinct_counts'])
    for m, scores in out.items():
        for control,d in scores['contrasts'].items():
            entries = [d['any'],d['votes'],d['majority']['minimum'],d['submitted']['minimum']]
            print(m,control,' | '.join('%.3f (%.3f, %.3f)'%(
                s['mean'],s['groups'][0],s.get('crossed_bound',s['crossed'])[0]) for s in entries))
    save(A/'reference_keys.json',dict(plan=lock,bootstrap=config,models=out,
         program=sha(Path(__file__)),design=sha(A/'REFERENCE_KEYS.md')))


if __name__ == '__main__':main()
