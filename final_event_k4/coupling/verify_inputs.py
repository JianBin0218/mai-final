"""From a frozen inventory reproduce source selection, mixture layout and schedules on CPU."""
import csv
import itertools
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from sources import (C, D, K, NUM, SELECTION_SEED, blocked_pairs, digest, freeze,
                     inventory, read, select, sha)
from pairing import check, PLAN, schedule, SEEDS
from domestic_select import N, SEED, LABEL_SHA, PROMPT, vid
from domestic_plan import GOLD, plan
from read_plan import read_lock


def snapshot():
    """Original workstation only. Remove this study's own downloads from the historic view."""
    from unittest.mock import patch
    original = Path.rglob
    def archived(path, pattern):
        return (p for p in original(path, pattern) if C not in p.parents)
    # A direct post-download inventory would count the new ESC files as old.
    with patch.object(Path, 'rglob', archived):
        pool, original_bans = inventory()
    saved = read(D / 'exclusions.json')
    for key, info in saved['pool'].items():
        assert info.pop('selection_seed') == SELECTION_SEED
    assert saved == original_bans, [k for k in saved if saved[k] != original_bans[k]]
    freeze(D / 'eligible.json', pool)
    print('Exact pre-download inventories restored from project metadata')


def selection():
    ex = read(D / 'exclusions.json')
    pool = read(D / 'eligible.json')
    data = read(D / 'sources.json')
    clips = read(D / 'mixtures.json')
    bad = blocked_pairs()
    parents = {x['src_file'] for g in read(K / 'groups.json')['train'] for x in g}
    assert len(parents) == 192 and parents <= set(ex['prior_esc'])
    assert bad == {tuple(t) for t in ex['blocked_pair_list']}
    banned = set(ex['prior_esc'] + ex['clotho'] + ex['urban'] + ex['prior_fsd'])
    user_bans = set(ex['blocked_user_hashes'])
    ids, users, sources, waves = set(), set(), set(), set()
    stems = {q['category']:q['stem'] for c in read(D/'training.json') for q in c['questions']}
    assert len(stems) == 49
    for tag in NUM:
        meta = ex['pool'][tag]
        before = pool[tag]
        assert digest(json.dumps(before, sort_keys=True).encode()) == meta['hash']
        assert len(before) == meta['rows']
        assert len({x.get('uploader_hash', x['id']) for x in before}) == meta['unique']
        candidates = [x for x in before if x.get('uploader_hash', '-') not in user_bans]
        assert meta['selection_seed'] == SELECTION_SEED
        assert select(candidates, tag, SELECTION_SEED) == data[tag]
        pairs = set()
        classes = Counter()
        assert len(data[tag]) == len(clips[tag]) == NUM[tag]
        for i, (grp, rendered) in enumerate(zip(data[tag], clips[tag])):
            assert len({x['target'] for x in grp}) == len(grp) == 4
            assert len(rendered['sources']) == 4 and rendered['gain'] > 0
            for r, info in zip(grp, rendered['sources']):
                assert r['id'] not in ids | banned
                assert r['stem'] == stems[r['target']]
                if tag == 'FSD':
                    assert r['id'] not in ex['all_esc']
                    assert r['uploader_hash'] not in user_bans | users
                    users.add(r['uploader_hash'])
                    assert info['sha256'] == r['sha256']
                ids.add(r['id'])
                sources.add(info['pcm'])
                classes[r['target']] += 1
                assert info['start'] == (220500 - info['frames'])//2 and info['rms'] > 0
            assert len(rendered['clips']) == 8
            for (a,b,t), row in zip(itertools.product(range(2), range(2,4), ('seq','overlap')),
                                    rendered['clips']):
                pair = tuple(sorted((grp[a]['target'], grp[b]['target'])))
                assert pair not in bad
                pairs.add(pair)
                assert (row['group'], row['tag'], row['timing']) == (i, tag, t)
                assert row['slots'] == [a,b] and row['bits'] == [int(k in (a,b)) for k in range(4)]
                assert row['stems'] == [r['stem'] for r in grp]
                waves.add(row['wave'])
        print(tag, len(classes), 'categories,', len(pairs), 'new cross-slot pairs')
        assert (len(classes), len(pairs)) == {'FSD':(19,105), 'ESC':(31,61)}[tag]
    assert len(ids) == len(sources) == 320 and len(users) == 256 and len(waves) == 640
    assert read(D/'prior_pcm.json')['common'] == 0


def domestic():
    """Reapply the event/video constraints and exact random allocation to the official labels."""
    expected = read(D / 'domestic_sources.json')
    known = set(expected['disjoint_prior'])
    file = K / 'cache/repair_fresh/public.tsv'
    assert sha(file) == expected['source'] == LABEL_SHA
    labels = defaultdict(set)
    with file.open() as f:
        for row in csv.DictReader(f, delimiter='\t'):
            labels[row['filename']].add(row['event_label'])
    assert len(labels) == 692
    ids = defaultdict(list)
    for p, lab in sorted(labels.items()):
        others = lab - {'Speech'}
        if vid(p) not in known and len(others) == 1:
            ids[next(iter(others)), int('Speech' in lab)].append(p)
    events = sorted(k for k, v in ids if v == 0 and (k,1) in ids)
    rng = random.Random(SEED)
    history = {k:[len(ids[k,v]) for v in (0,1)] for k in events}
    assert len(history) == 7 and history == expected['distribution']
    for k in events:
        for v in (1,0):
            rng.shuffle(ids[k,v])
    pool = defaultdict(list)
    seen = set(known)
    for k in sorted(events, key=lambda k:(min(history[k]),k)):
        for x in ids[k,1]:
            if vid(x) in seen:
                continue
            y = next((y for y in ids[k,0] if vid(y) not in seen and vid(y) != vid(x)), None)
            if y is None:
                break
            pool[k].append((x,y))
            seen.update([vid(x),vid(y)])
    selected = defaultdict(list)
    for _ in range(N*2):
        k = min((k for k in events if pool[k]), key=lambda k:(len(selected.get(k, ())), rng.random()))
        selected[k].append(pool[k].pop(0))
    assert {k:len(v) for k,v in selected.items()} == expected['selection']
    prompts = read(K/'polarity_transfer/stems.json')
    pcm = read(D / 'domestic_audio.json')['items']
    actual = set()
    for i, g in enumerate(expected['groups']):
        names = sorted((k for k in selected if selected[k]),
                       key=lambda k:(-len(selected[k]),rng.random()))[:2]
        if rng.randrange(2):
            names.reverse()
        files = list(itertools.chain.from_iterable(selected[k].pop() for k in names))
        assert [Path(c['path']).name for c in g] == files
        assert [c['bits'] for c in g] == GOLD
        for p, c in zip(files, g):
            assert c['group'] == i and c['video'] == vid(p) and vid(p) not in known
            assert sorted(labels[p]) == c['labels']
            assert c['stems'] == [prompts[k] for k in names] + [PROMPT]
            assert pcm[p]['frames'] > 0 and len(pcm[p]['wave']) == 64
            actual.add(vid(p))
    assert len(pcm) == len({r['pcm'] for r in pcm.values()}) == len(actual) == 4*N
    print('Reproduced selection of', len(actual), 'videos from official DESED public labels')


def verify_inputs():
    assert __debug__ and sha(D/'PROTOCOL.md') == PLAN
    for path, expected in read(D / 'fit_design.json')['inputs'].items():
        assert sha(Path(path)) == expected, path
    train = read(D/'training.json')
    assert train == read(K/'clips.json')['train']
    stored = read(D/'schedules.json')
    for seed in SEEDS:
        seq = schedule(seed, train)
        assert stored[str(seed)] == dict(sequence=seq, hist=check(seq,train))
    print('All fit inputs and schedules verified')
    selection()
    domestic()
    print('Read and speech plans', read_lock(), plan())


if __name__ == '__main__':
    if '--workstation-inventory' in sys.argv:
        snapshot()
    verify_inputs()
