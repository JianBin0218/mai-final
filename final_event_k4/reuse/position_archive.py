"""Supply previously hashed development records to the locked read timer."""
import gzip
import hashlib
import json
import os
import sys
import numpy as np
from worker import A, C, D
from sources import freeze, read, sha


def inspect(m, cache=False):
    # The two old jobs independently recorded the same feature manifest.
    pos = A / m / 'positions_dev'
    fact = A / m / 'factor_dev'
    x = read(pos / 'complete.json')
    y = read(fact / 'complete.json')
    assert x['job']['model'] == y['job']['model'] == m
    assert x['job']['stage'] == y['job']['stage'] == 'dev'
    assert x['job']['packets'] == y['job']['source']
    assert x['device'] == y['device']
    assert len(x['files']) == len(y['records']) == 32
    rows = []
    records = []
    for i, group in enumerate(read(D / 'mixtures.json')['FSD'][:32]):
        key = f'{i:02d}'
        part = pos / (key + '.json.gz')
        assert sha(part) == x['files'][part.name]
        item = json.loads(gzip.decompress(part.read_bytes()))
        assert item['key'] == key and item['job'] == x['job']
        clips = group['clips'][::2]
        assert len(clips) == len(item['items']) == 4
        assert [c['wave'] for c in clips] == [r['source'] for r in item['items']]
        digests = [r['packet'] for r in item['items']]
        rows.append(dict(key=key, file=y['records'][key], packets=digests))
        if cache:
            path = C / 'factor' / m / 'dev' / (key + '.npz')
            assert sha(path) == rows[-1]['file']
            with np.load(path, allow_pickle=False) as z:
                data = z['full']
            assert data.dtype == np.uint8 and data.shape == (4, dict(qwen=32768, dasheng=28672)[m])
            assert [hashlib.sha256(b.tobytes()).hexdigest() for b in data] == digests
            records.append((key, clips, [b.copy() for b in data]))
    assert len(rows) == 32
    sources = ('position_archive.py', 'position_retime.py', 'position_time.py', 'retime_dispatch.py')
    proof = dict(model=m, positions=sha(pos/'complete.json'), factor=sha(fact/'complete.json'),
                 features=x['job']['packets'], programs={p:sha(A/p) for p in sources}, rows=rows)
    return proof, records


def verify(m, cache=False):
    proof, records = inspect(m, cache)
    assert read(A / m / 'timing_packets.json') == proof
    return records


if __name__ == '__main__':
    assert __debug__ and os.sched_getaffinity(0) <= set(range(4))
    assert sys.argv[1:] in ([], ['--cache'], ['--capture'])
    for model in ('qwen', 'dasheng'):
        if '--capture' in sys.argv:
            freeze(A / model / 'timing_packets.json', inspect(model, True)[0])
        batches = verify(model, len(sys.argv) > 1)
        print(model, '128 development packet hashes verified, cache batches read', len(batches))
