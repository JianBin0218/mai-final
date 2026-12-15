"""Independent numerical check of the exact intervals, using the study arrays.

Run with NumPy from a source checkout. The poster kit needs only exact.py.
"""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
RUN = HERE.parents[2]/'reuse'
UNITS = dict(transfer=32, retention=16, single=64, timing=32, current=32, matched=32)


def observations(model, policy):
    folder = RUN/model
    manifest = json.loads((folder/'results.json').read_bytes())
    path = folder/'observations.npz'
    assert sha256(path.read_bytes()).hexdigest() == manifest['observations']
    assert policy == manifest['policy']
    with np.load(path, allow_pickle=False) as source:
        def read(key, metric='redirect_pair'):
            return np.broadcast_to(source[f'familiar_seq/{key}/{metric}'], (80, 6))

        return dict(transfer=read(policy)-read('matched'),
                    retention=read(policy, 'match_pair')-read('matched', 'match_pair'),
                    single=read(policy, 'redirect'), timing=read('rebind')-read('q4_early'),
                    matched=read('matched'), current=read(policy))


def via_fourier(data, draws):
    # Sum conditional densities on the common integer support. Zero padding
    # prevents wraparound at both ends, including for negative differences.
    points = data @ np.array(list(draws)).T
    n = len(data)
    low = points.min()
    top = n*(points.max()-low)
    size = 1 << int(top).bit_length()
    transform = np.zeros(1+size//2, dtype=complex)
    for column, weight in zip(points.T, draws.values(), strict=True):
        single = np.bincount(column-low)/n
        transform += weight*np.fft.rfft(single, n=size)**n
    probabilities = np.fft.irfft(transform, n=size)/sum(draws.values())
    assert probabilities.min() > -1.e-12
    assert np.abs(probabilities[top+1:]).sum() < 1.e-10
    cdf = probabilities.cumsum()
    assert abs(cdf[-1]-1) < 1.e-11
    cuts = [.025, .975]
    at = np.searchsorted(cdf, cuts)
    # Both ranks at each interpolated quantile lie inside one jump.
    before = np.concatenate(([0.0], cdf))[at]
    assert np.all(before+1.e-10 < cuts) and np.all(cdf[at]-1.e-10 > cuts)
    return at + n*low


def main():
    assert __debug__ and os.sched_getaffinity(0) <= set(range(4))
    out = json.loads((HERE/'exact.json').read_bytes())
    raw = (HERE.parent/'explorer.html').read_bytes()
    assert sha256(raw).hexdigest() == out['explorer_sha256']
    code = runpy.run_path(str(HERE/'exact.py'))
    view = code['decode'](raw)
    # Count every ordered fit draw directly, independently of factorial weights.
    fits = Counter(tuple(order.count(i) for i in range(6)) for order in product(range(6), repeat=6))
    assert len(fits) == 462 and sum(fits.values()) == 46656
    draws = {'groups': {(1,)*6: 1}, 'crossed': fits}
    cells = endpoints = 0
    for model, record in out['models'].items():
        archive = observations(model, record['method'])
        decoded = code['matrices'](view['models'][model])
        for name, values in archive.items():
            row = record['outcomes'][name]
            counts = (values*UNITS[name]).astype(int)
            assert np.array_equal(values*UNITS[name], counts)
            assert np.array_equal(counts, decoded[name])
            assert row['total'] == counts.sum() and row['units'] == UNITS[name]*counts.size
            cells += counts.size
            if name in ('matched', 'current'):
                continue
            for method, weights in draws.items():
                indices = via_fourier(counts, weights)
                np.testing.assert_allclose(100*indices/row['units'], row[method]['interval'], rtol=0, atol=1.e-12)
                endpoints += 2
        print(model, 'checked against the study arrays and Fourier convolutions', flush=True)
    assert (cells, endpoints) == (5760, 32)
    print(cells, 'group-by-fit cell counts and', endpoints, 'interval endpoints verified')


if __name__ == '__main__':
    main()
