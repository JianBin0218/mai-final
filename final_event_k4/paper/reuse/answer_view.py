"""Render the 328 prespecified short-answer trials, including every initial write."""
import os
from pathlib import Path

from design import A, MODELS, SEEDS, read, sha
from open_report import normalized
from reply_data import cohorts, references
from reply_report import records, STEPS, tag, ARMS
from recovery_view import trim
from word_agreement import PARTS, normal

HERE = Path(__file__).resolve().parent
CODES = ('adaptive', 'frame', 'opus')


def pack(out, allowed, raw):
    t = normalized(out['text'])
    assert t == normal(out['text'])
    return [out['text'], t in allowed, t == raw, t]


def attach(db):
    lock = tag()
    checks = read(A / 'word_agreement.json')
    assert checks['plan'] == lock
    clips, swap = cohorts()
    labels = references()
    keys = sorted(k for k in clips if k[0] in 'fw')
    assert len(keys) == 164 and len(set(keys)) == 164
    data = []
    for k in keys:
        c = clips[k]
        audio = Path(c['path'])
        assert audio.is_relative_to('final_event_k4/cache/reuse') and audio.name == k + '.wav'
        assert swap[k] != k and swap[swap[k]] == k
        assert len(c['stems']) == 4 and len(c['prompts']) == len(labels[k]) == 2
        assert all(len(g) == 3 for g in labels[k])
        data.append(dict(key=k, seconds=c['duration'], swap=keys.index(swap[k]), stems=c['stems'],
                         prompts=c['prompts'], refs=labels[k], path=os.path.relpath(audio, HERE)))
    if 'field' in db:
        assert [v['key'] for v in db['field']] == keys[:80]
        assert all(c['key'][0] == 'f' for c in data[:80])
    db['words'] = dict(files=data, plan=lock[:12], codes=CODES)
    for m in MODELS:
        report = read(A / m / 'reply_results.json')
        assert report['plan'] == lock and report['conditions']['primary']['questions'] == 328
        details = checks['models'][m]
        assert details['report'] == sha(A / m / 'reply_results.json')
        recount = details['samples']['primary']
        written, decoded, opus = [records(m, step, lock) for step in STEPS]
        items = []
        for k in keys:
            source, target = written[k], decoded[k]
            assert target['other'] == swap[k]
            for code in ('adaptive', 'frame'):
                for prefix, key in (('', k), ('swap_', swap[k])):
                    assert target['hashes'][prefix + code] == written[key]['archive']['codes'][code]['file']
            texts = {**source['outputs'], **target['outputs'], **opus[k]['outputs']}
            assert set(texts) == set(ARMS)
            for n in range(2):
                raw = normalized(texts['full'][n]['text'])
                allowed = set(map(normalized, labels[k][n]))
                assert raw and '' not in allowed
                row = {method:pack(arr[n], allowed, raw) for method, arr in texts.items() if method != 'matched'}
                row['matched'] = [pack(z, allowed, raw) for z in texts['matched'][n::2]]
                assert len(row['matched']) == 4 * len(SEEDS)
                items.append(row)
        stats = report['conditions']['primary']
        for method in ARMS:
            cells = [v for r in items for v in (r[method] if method == 'matched' else [r[method]])]
            for index, metric in [(1, 'any'), (2, 'exact_full')]:
                observed = 100*sum(v[index] for v in cells)/len(cells)
                assert abs(observed - stats['summary'][method][metric]['mean']) < 1e-9
        for code in CODES:
            counts = [0]*6
            for r in items:
                ok, same = r[code][1:3]
                counts[(0 if r['full'][1] else 3) + (0 if same else 1 if ok == r['full'][1] else 2)] += 1
            assert counts == [recount['summary'][code][key]['count'] for key in PARTS]
        diff = {key:{q:trim(t[q]) for q in ('any','exact_full')} for key,t in stats['contrasts'].items()}
        db['models'][m]['words'] = dict(items=items, diff=diff, passed=all(
            x['passed'] for x in stats['tests']['adaptive'].values()))
    tie_inputs(db)


def tie_inputs(db):
    """Emit only bootstrap columns needed for the full-vs-Adaptive stress test."""
    import base64
    import numpy as np
    from reference_keys import choices
    meta = read(A/'reference_keys.json')
    assert meta['plan'] == sha(A/'reply_plan.json')
    assert meta['program'] == sha(A/'reference_keys.py')
    plan = read(A/'reply_plan.json')
    assert meta['bootstrap'] == plan['bootstrap']
    words = db['words']
    models = meta['models']
    order = models[MODELS[0]]['order']
    position = {(k,j):i for i,(k,j) in enumerate(order)}
    records = words['files']
    assert len(position) == 328
    coords = [position[r['key'],j] for r in records for j in range(2)]
    assignment = np.array(coords)//4
    assert (np.bincount(assignment) == 4).all()
    for i,doc in enumerate(records):
        assert assignment[2*i] == assignment[2*doc['swap']]
    labels = [[normalized(y) for y in refs] for doc in records for refs in doc['refs']]
    allow = np.array([choices(y) for y in labels])
    ties = [i for i,row in enumerate(labels) if len(set(row)) == 3]
    assert len(ties) == 119
    kept = set()
    deltas = {}
    for m in MODELS:
        assert models[m]['order'] == order
        assert models[m]['report'] == sha(A/m/'reply_results.json')
        pack = db['models'][m]['words']
        matrix = np.array([[(row['adaptive'][3] == r) - (row['full'][3] == r) for r in ref]
                           for ref,row in zip(labels,pack['items'],strict=True)])
        assert matrix.shape == (328,3)
        deltas[m] = matrix
        keys = models[m]['contrasts']['full']['majority']
        live = [i for i in ties if np.ptp(matrix[i])]
        assert len(live) == keys['variable']
        kept.update(assignment[(allow & (matrix!=0)).any(1)].tolist())
        pack['ties'] = dict(live=live)
    # Keep zeros in the resampling design. Only project the already drawn
    # multiplicities, so a redundant cluster is never dropped from a draw.
    columns = sorted(kept)
    col = [columns.index(g) if g in kept else -1 for g in assignment]
    conf = meta['bootstrap']
    rows = np.random.default_rng(conf['groups']).multinomial(82, np.full(82,1/82),conf['n'])
    w = rows[:,columns]
    assert w.shape[0] == 20000 and 0 <= w.min() <= w.max() < 16
    raw = w.ravel().astype(np.uint8)
    packed = raw[::2] | (raw[1::2] << 4)
    assert np.array_equal(np.column_stack((packed & 15, packed >> 4)).ravel(),raw)
    words['ties'] = dict(labels=labels, fixed=allow.argmax(1).tolist(), ids=ties,
                         columns=len(columns), group=col, draws=len(w),
                         packed=base64.b64encode(packed.tobytes()).decode('ascii'))
    for m in MODELS:
        extrema = models[m]['contrasts']['full']['majority']
        pack = db['models'][m]['words']['ties']
        for direction, sign in [('minimum',1),('maximum',-1)]:
            ref = extrema[direction]
            key = [int(ref['key'][i]) for i in coords]
            assert all(allow[i,r] for i,r in enumerate(key))
            v = deltas[m][np.arange(len(key)),key]
            np.testing.assert_array_equal(v,sign*np.min(np.where(allow,sign*deltas[m],2),axis=1))
            totals = np.zeros(82,dtype=np.int64)
            np.add.at(totals,assignment,v)
            full = rows @ totals
            assert np.array_equal(w @ totals[columns],full)
            values = [v.sum(), *np.quantile(full,[.025,.975])]
            assert np.allclose(np.array(values)*(100/328), trim(ref),atol=1e-10,rtol=0)
            pack[direction] = dict(key=''.join(str(key[i]) for i in ties),stats=trim(ref))
