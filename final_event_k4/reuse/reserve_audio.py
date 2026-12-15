"""Prepare the two reserve sets without running an encoder or opening scores."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import sys
from worker import A, C, D, K
from sources import freeze, read, sha, digest
from reserve import PARTS, FAMILIES, PROMPTS
from inventory import VISIBLE, HELD

PIN = 'aded10234732dbc8d6a0c2573478788f1ee72a2fb61ceb16010f18afb9eb9694'
BASE = C/'reserve'


def verify():
    assert sha(A/'reserve.json') == PIN
    data = read(A/'reserve.json')
    earlier = read(A/'sources.json')
    past = [r for seq in earlier.values() for g in seq for r in g]
    ex = read(A/'exclusions.json')
    people = set(ex['uploader_hashes']) | {r['uploader_hash'] for r in past}
    people.update(r['author'] for r in read(A/'crowd.json')['recordings'])
    blocked = set(ex['parent_ids']) | {r['id'] for r in past}
    for name, n in PARTS.items():
        groups = data['parts'][name]
        assert len(groups) == n
        for group in groups:
            labels = {r['source_label'] for r in group}
            assert len(labels) == len(group) == 4
            if name == 'novel':
                assert all(len(fam & labels) < 2 for fam in FAMILIES)
            for r in group:
                assert r['uploader_hash'] not in people and r['id'] not in blocked
                labels = set(r['tags'])
                assert not set(VISIBLE) & labels
                vocab = HELD if name == 'repeat' else PROMPTS
                assert name == 'repeat' or not labels & set(HELD)
                assert labels & set(vocab) == {r['target']} == {r['source_label']}
                assert r['stem'] == 'Can you hear ' + vocab[r['target']] + '?'
                people.add(r['uploader_hash'])
                blocked.add(r['id'])
    return data['parts']


def download():
    import fetch
    fetch.C = BASE
    (BASE/'audio').mkdir(exist_ok=True, parents=True)
    records = [r for groups in verify().values() for g in groups for r in g]
    failed = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, err in enumerate(pool.map(fetch.fetch, records), 1):
            if err is not None:
                failed.append(err)
            if not i % 64:
                print(i, 'checked, failures', len(failed), flush=True)
    if failed:
        raise RuntimeError(f'Retry the pinned sources. {failed}')


def prior():
    import soundfile as sf
    import render
    cache = K/'cache'
    files = set()
    for folder in (K/'sources', cache/'dev', cache/'confirm/audio', cache/'opus_confirm/audio',
                   K/'query_transfer/urban/sources', K/'query_transfer/replication/sources',
                   cache/'coupling/audio', cache/'coupling/domestic', cache/'repair_fresh',
                   K/'query_transfer/audio', Path('/tmp2/b12902071/m_final/data')):
        files.update(folder.rglob('*.wav'))
    seen = {render.fingerprint(p) for p in files if sf.info(p).samplerate == 44100}
    assert digest('\n'.join(sorted(seen)).encode()) == read(A/'pcm.json')['prior_digest']
    rendered = read(A/'rendered.json')
    seen.update(r['pcm'] for seq in rendered.values() for g in seq for r in g.get('sources', []))
    seen.update(c['pcm'] for g in rendered['home'] for c in g['clips'])
    seen.update(r['pcm'] for r in read(A/'crowd.json')['recordings'])
    return seen


def create(check=False,restore=False):
    import fetch
    import render
    import soundfile as sf
    import numpy as np
    parts = verify()
    if check:
        history = read(A/'reserve_waves.json')['history']
        skip = {tuple(x) for x in history['removed']}
    else:
        seen = prior()
        hits = defaultdict(list)
        for name, groups in parts.items():
            for i, g in enumerate(groups):
                for r in g:
                    path = BASE/'audio'/r['name']
                    fetch.verify(r, path.read_bytes())
                    hits[render.fingerprint(path)].append((name, i))
        skip = {label for key, items in hits.items() if key in seen or len(items)>1 for label in items}
        history = dict(previous=len(seen), digest=digest('\n'.join(sorted(seen)).encode()),
                       distinct=len(hits), removed=sorted(skip))
    print(history, flush=True)
    def source(row):
        path = BASE/'audio'/row['name']
        fetch.verify(row, path.read_bytes())
        x, sr = sf.read(path, dtype='float64')
        assert sr == render.RATE and x.ndim == 1 and .299 <= len(x)/sr <= 5.
        a = np.zeros(render.SLOT, dtype=np.float64)
        start = (render.SLOT-len(x))//2
        a[start:start+len(x)] = x
        rms = np.sqrt(np.mean(a*a))
        assert np.isfinite(rms) and rms > 0
        return a/rms, dict(frames=len(x), start=start, pcm=render.fingerprint(path), sha256=sha(path), rms=rms)
    render.source = source
    render.C = BASE
    render.OFFSETS = {'seq': (0, render.SLOT+render.GAP)}
    (BASE/'mixtures').mkdir(parents=True, exist_ok=True)
    out = {k:[dict(index=i, **render.render_group(k, i, g, restore or not check))
              for i,g in enumerate(groups) if (k,i) not in skip] for k,groups in parts.items()}
    keys = [x['wave'] for seq in out.values() for g in seq for x in g['clips']]
    keys0 = {x['wave'] for seq in read(A/'rendered.json').values() for g in seq for x in g['clips']}
    assert len(set(keys)) == len(keys) == 4*(sum(PARTS.values())-len(skip))
    assert not keys0 & set(keys)
    print('reserve', {k:len(v) for k,v in out.items()}, len(keys), 'sequential recordings', flush=True)
    freeze(A/'reserve_waves.json', dict(pin=PIN, history=history, parts=out))


if __name__ == '__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    for command in sys.argv[1:]:
        {'download':download, 'create':create, 'verify':lambda:create(True), 'restore':lambda:create(True,True), 'check':verify}[command]()
