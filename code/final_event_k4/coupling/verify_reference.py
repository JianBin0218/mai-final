"""Check the provenance of the six frozen reference writers without importing model code."""
import hashlib
import json
import random

from pairing import D, K, MODELS, ORIGINAL, archive_paths, read, save, sha


def evidence():
    # Historical scripts document how the supplied inputs were fitted. They are
    # not entry points for scoring the new test set.
    files = {K / f for f in (
        'protocol.txt', 'third_model/protocol.txt', 'decision_axis/protocol.txt',
        'third_model/readout/protocol.txt', 'query_transfer/single_clip/protocol.txt',
        'decision_axis/experiment_axis.py', 'query_transfer/single_clip/decoder.py',
        'third_model/readout_experiment.py')}
    for m in MODELS:
        for seed in ORIGINAL:
            w, a, r = archive_paths(m, seed)
            files.update((w.with_name('run.json'), a.with_name('audit.json')))
            if m == 'dasheng':
                files.add(r.with_name('audit.json'))
    return files


def old_schedule(train, seed):
    # The reference runs assigned layouts independently and reversed each on
    # the second pass. The new cross-slot design also balances within quartet.
    rng = random.Random(seed)
    order = [[rng.randrange(2) for _ in c['questions']] for c in train]
    schedule = []
    for visit in (0, 1):
        rows = list(range(len(train)))
        rng.shuffle(rows)
        schedule.extend((i, [o ^ visit for o in order[i]]) for i in rows)
    assert len(schedule) == 384
    return hashlib.sha256(json.dumps(schedule).encode()).hexdigest()


def main():
    import numpy as np
    assert __debug__
    design = read(D/'fit_design.json')
    train = read(D/'training.json')
    assert train == read(K/'clips.json')['train']
    labels = sorted({q['stem'] for row in train for q in row['questions']})
    assert len(labels) == 49
    rows = []
    for m in MODELS:
        width = 4096 if m == 'qwen' else 3584
        for seed in ORIGINAL:
            w, a, r = archive_paths(m, seed)
            for f in (w, a, r):
                assert sha(f) == design['inputs'][str(f)]
            log, meta = read(w.with_name('run.json')), read(a.with_name('audit.json'))
            fit = log['train']['question'] if m == 'qwen' else log['training']
            assert log['seed'] == meta['seed'] == seed
            assert fit['steps'] == 384 and log['k'] == 4
            assert log['trainable_parameters'] == 6 * width
            assert log.get('model_revision',log.get('revision')) == design['revisions'][m]
            assert log['schedule_sha256'] == old_schedule(train,seed)
            assert log['clips_sha256'] == sha(K/'clips.json')
            assert log['protocol_sha256'] == sha(K/('protocol.txt' if m=='qwen' else 'third_model/protocol.txt'))
            assert sha(w) == fit['checkpoint_sha256'] == meta['source']
            assert sha(a) == meta['axis_sha256'] and meta['training_groups'] == 48
            assert meta['protocol'] == sha(K/'decision_axis/protocol.txt')
            with np.load(r, allow_pickle=False) as bank:
                assert str(bank['checkpoint']) == sha(w) and int(bank['seed']) == seed
                assert bank['labels'].tolist() == labels
                assert bank['ridge'].shape == (49,4*width) and bank['ridge_bias'].shape == (49,)
                assert np.isfinite(bank['ridge']).all() and np.isfinite(bank['ridge_bias']).all()
            if m == 'dasheng':
                note = read(r.with_name('audit.json'))
                assert note['writer_sha256'] == sha(w) and note['decoder_sha256'] == sha(r)
                assert note['seed'] == seed and note['training_recordings'] == 192
                assert note['protocol_sha256'] == sha(K/'third_model/readout/protocol.txt')
            rows.append(dict(model=m, seed=seed, writer=sha(w), direction=sha(a), ridge=sha(r),
                             schedule=log['schedule_sha256'], steps=fit['steps']))
    save(D/'reference.json',dict(records=rows, files={str(f):sha(f) for f in sorted(evidence())}))
    print('Verified reference schedules, training records and writer, axis and ridge identities for',len(rows),'fits')


if __name__ == '__main__':
    main()
