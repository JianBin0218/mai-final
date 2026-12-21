"""Acoustic control. Build pairs in fixed text order and swap one waveform component."""
import gzip
import itertools
import json
import numpy as np
from pairing import D, MODELS, NUM, read, save, sha
from replay import COLUMNS, POLICIES, TIMINGS, summarize

PLAN = 'ffd96194b1089df3328895a4057a4c0b895e426220660c03c6c34f7fecbc5849'


def matrix(clips, arm):
    if arm == 'reference':
        a = [[r['core'] for r in c['ref']] for c in clips]
        raw = np.array(a).swapaxes(0, 1)[:, :, :, 0]
    elif arm == 'full':
        raw = np.repeat(np.array([c['full'][0] for c in clips])[None, :, None], 4, axis=2)
    else:
        raw = np.array([[r['core'] for r in c['policy'][arm]] for c in clips]).swapaxes(0, 1)
    assert raw.shape[1:] == (4, 4, 4, 2, 2) and np.isfinite(raw).all()
    return raw.argmax(axis=-1) == [0, 1]


def audit(arr):
    # axes: seed, first sound, second sound, writer, target, option order
    a = arr.reshape(-1, 2, 2, 4, 4, 2)
    # seed, writing slot, event held fixed, event varied, layout, writer, target
    first = a[:, :, :, :2, 2:, :].transpose(0, 2, 1, 5, 3, 4)
    second = a[:, :, :, 2:, :2, :].transpose(0, 1, 2, 5, 3, 4)
    y = np.stack([first, second], axis=1)
    assert y.shape[1:] == (2, 2, 2, 2, 2, 2)
    # n counts agreements with writer truth. The text-ordered g has no access to it.
    g = (y[..., 0, :].sum(-1) - y[..., 1, :].sum(-1))
    g = (g == 2).astype(int) - (g == -2)
    d = (g[:, :, :, 0] - g[:, :, :, 1]) * .5
    n = (y == np.eye(2, dtype=bool)[None, None, None, :, None, :, None]).sum((-1, -2))
    ok = y == np.eye(2, dtype=bool)[None, None, :, None, None, None, :]
    mean = lambda q: q.reshape(len(q), -1).mean(axis=1)
    both, neither = mean(ok.all(-1)), mean(~ok.any(-1))
    s = mean(d)
    f, r = mean(n == 4), mean(n == 0)
    align = mean(.5*n - 1)
    q = mean(ok)
    np.testing.assert_array_equal(s, f-r)
    np.testing.assert_array_equal(2*q-1, both-neither)
    np.testing.assert_array_equal(align, s + .5*(mean(n == 3)-mean(n == 1)))
    assert np.all(f+r+both+neither <= 1)
    pos, neg = mean(d == 1), mean(d == -1)
    pos2, neg2 = mean((d == 1).all(-1)), mean((d == -1).all(-1))
    return dict(S=s, F=f, R=r, alignment=align, redirect=q, both_correct=both,
                neither=neither, count_three=mean(n == 3), count_one=mean(n == 1),
                forward_eight=pos, reverse_eight=neg, signed_eight=pos-neg,
                forward_sixteen=pos2, reverse_sixteen=neg2, signed_sixteen=pos2-neg2)


def controls():
    # Enumerate all 16 answer patterns. Single examples are repeated in text order.
    cases = np.array(list(itertools.product([0, 1], repeat=4))).reshape(16, 2, 2)
    waves = np.zeros((16, 4, 4, 4, 2), bool)
    # A rule with arbitrary biases for each noun and for each layout.
    for j in range(2):
        waves[:, :, :2, 2:, j] = cases[:, None] ^ j
        waves[:, :, 2:, :2, j] = cases[:, None, ::-1] ^ j
    v = audit(waves)
    for key in ['S', 'alignment', 'forward_eight', 'reverse_eight']:
        assert not v[key].any()
    # Every possible response pattern to the two waveforms (256).
    a = np.zeros((256, 4, 4, 4, 2), bool)
    for i, (p, q) in enumerate(itertools.product(cases, repeat=2)):
        a[i, :2, :2, 2:] = p[..., None]
        a[i, 2:, :2, 2:] = q[..., None]
        a[i, ::2, 2:, :2] = p[..., None]
        a[i, 1::2, 2:, :2] = q[..., None]
    chk = audit(a)
    for key in ['S', 'signed_eight', 'signed_sixteen']:
        assert chk[key].min() == -1 and chk[key].max() == 1
    assert chk['forward_eight'].sum() == 1 and chk['reverse_eight'].sum() == 1
    perfect = np.array([[1,0,1,0],[1,0,0,1],[0,1,1,0],[0,1,0,1]], dtype=bool)
    a[:] = perfect[None, :, None, :, None]
    state = audit(a)
    assert state['both_correct'].min() == 1 and not state['S'].any()
    # Property checks on arbitrary noisy decisions across all axes.
    audit(np.random.default_rng(4321).integers(2, size=(50, 4, 4, 4, 2)).astype(bool))


def main():
    assert __debug__ and sha(D / 'SOURCE_CHANGE.md') == PLAN
    controls()
    manifest = read(D / 'mixtures.json')
    for model in MODELS:
        root = D / model
        prior = read(root / 'summary.json')
        done = read(root / 'test/complete.json')
        out = {}
        for tag, n in NUM.items():
            storage = {t: {arm: [] for arm in POLICIES} for t in TIMINGS}
            for g in range(n):
                p = root / 'test' / f'{tag}-{g:02d}.json.gz'
                assert sha(p) == done['files'][p.name]
                batch = json.loads(gzip.decompress(p.read_bytes()))
                wave = manifest[tag][g]['clips']
                assert [c['path'] for c in batch['clips']] == [c['path'] for c in wave]
                for t in TIMINGS:
                    ids = [i for i, c in enumerate(wave) if c['timing'] == t]
                    assert [wave[i]['slots'] for i in ids] == [[0,2],[0,3],[1,2],[1,3]]
                    for arm in POLICIES:
                        records = matrix([batch['clips'][i] for i in ids], arm)
                        storage[t][arm].append(audit(records))
            out[tag] = {}
            for t, results in storage.items():
                table = {a: {k: np.stack([r[k] for r in v]) for k in v[0]} for a, v in results.items()}
                table['agree_minus_oppose'] = {k: x-table['oppose'][k] for k, x in table['agree'].items()}
                estimates = {a: summarize(v) for a, v in table.items()}
                for a, row in estimates.items():
                    for k in ('S', 'F', 'R', 'alignment', 'both_correct', 'redirect'):
                        ref = prior['datasets'][tag][t]['est'][a][k]
                        np.testing.assert_allclose(row[k], ref, atol=1e-9, rtol=0)
                out[tag][t] = estimates
        save(root / 'source_change.json', dict(model=model, plan=PLAN, columns=COLUMNS,
                                               design=prior['design'], datasets=out))
        print(model, 'waveform pairs agree with every main estimate and interval')


if __name__ == '__main__':
    main()
