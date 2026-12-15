"""One replication using new uploaders and a reserved transfer to unused questions."""
import collections
import json
import os
import re
import random
import sys
from worker import A, D
from sources import digest, freeze, read, sha
from inventory import inventory, VISIBLE, HELD
from allocate import choose

# The unit of resampling is a crossed set of four parents. The second set also
# excludes the original question labels from each parent's annotation.
PARTS = {'repeat': 128, 'novel': 64}
PROMPTS = {
    'Squeak': 'a squeak', 'Whoosh_and_swoosh_and_swish': 'a whooshing sound',
    'Fart': 'someone passing gas', 'Thump_and_thud': 'a thud', 'Chink_and_clink': 'a clinking sound',
    'Writing': 'someone writing', 'Dishes_and_pots_and_pans': 'dishes or pots and pans',
    'Keys_jangling': 'keys jangling', 'Crushing': 'something being crushed',
    'Hiss': 'a hissing sound', 'Rattle': 'a rattling sound', 'Drawer_open_or_close': 'a drawer opening or closing',
    'Sliding_door': 'a sliding door', 'Bowed_string_instrument': 'a bowed string instrument',
    'Microwave_oven': 'a microwave oven', 'Hammer': 'a hammer', 'Shout': 'someone shouting',
    'Sink_(filling_or_washing)': 'a sink being used', 'Packing_tape_and_duct_tape': 'adhesive tape',
    'Wind_instrument_and_woodwind_instrument': 'a wind instrument', 'Sigh': 'someone sighing',
    'Chime': 'a chime', 'Slam': 'a slam', 'Doorbell': 'a doorbell',
    'Marimba_and_xylophone': 'a marimba or xylophone', 'Cheering': 'cheering',
    'Scratching_(performance_technique)': 'a DJ scratching a record',
    'Typewriter': 'a typewriter', 'Cupboard_open_or_close': 'a cupboard opening or closing',
    'Ratchet_and_pawl': 'a ratchet', 'Rattle_(instrument)': 'a musical rattle',
    'Water_tap_and_faucet': 'a faucet', 'Cowbell': 'a cowbell',
    'Wind_chime': 'a wind chime', 'Run': 'someone running', 'Car': 'a car'
}


# Avoid combinations with especially ambiguous binary labels. The same
# annotation scheme is an imperfect proxy for actual acoustic absence.
FAMILIES = [
    {'Rattle', 'Rattle_(instrument)', 'Ratchet_and_pawl', 'Keys_jangling'},
    {'Thump_and_thud', 'Slam', 'Hammer', 'Drawer_open_or_close', 'Cupboard_open_or_close', 'Sliding_door'},
    {'Doorbell', 'Chime', 'Cowbell', 'Wind_chime'},
    {'Chink_and_clink', 'Dishes_and_pots_and_pans', 'Keys_jangling', 'Cowbell'},
    {'Sink_(filling_or_washing)', 'Water_tap_and_faucet'},
    {'Shout', 'Cheering'}, {'Writing', 'Typewriter'}
]


def distinct(rows, size, seed):
    rng = random.Random(seed)
    slots = collections.defaultdict(list)
    for r in sorted(rows, key=lambda x:x['id']):
        slots[r['target']].append(r)
    for v in slots.values():
        rng.shuffle(v)
    count, occupied, out = collections.Counter(), set(), []
    for _ in range(size):
        order = sorted(slots, key=lambda k:(count[k],rng.random()))
        group, names = [], set()
        for k in order:
            if any(k in fam and fam & names for fam in FAMILIES):
                continue
            r = next((x for x in slots[k] if x['uploader_hash'] not in occupied), None)
            if r is not None:
                occupied.add(r['uploader_hash'])
                group.append(r)
                count[k] += 1
                names.add(k)
                if len(names) == 4:
                    break
        if len(group) < 4:
            return None
        rng.shuffle(group)
        out.append(group)
    return out


def allocate():
    pools, raw, ex = inventory()
    stage1 = read(A/'sources.json')
    crowd = read(A/'crowd.json')['recordings']
    used = {v['uploader_hash'] for groups in stage1.values() for g in groups for v in g}
    used.update(r['author'] for r in crowd)
    bad_ids = {i for r in crowd for i in re.findall('/sounds/([0-9]+)', r['source'])}
    assert not set(PROMPTS) & (set(VISIBLE) | set(HELD))
    stems = {q['stem'] for c in read(D/'training.json') for q in c['questions']}
    stems.update(r['stem'] for groups in stage1.values() for g in groups for r in g)
    assert not {f'Can you hear {w}?' for w in PROMPTS.values()} & stems
    extra = []
    for x in raw:
        if x['bytes'] > 5*88200 + 44 or set(x['tags']) & (set(VISIBLE) | set(HELD)):
            continue
        labels = set(x['tags']) & set(PROMPTS)
        if len(labels) != 1:
            continue
        label = labels.pop()
        extra.append(dict(**x, source_label=label, target=label, stem=f'Can you hear {PROMPTS[label]}?'))
    all_rows = {'repeat': pools['unseen'], 'novel': extra}
    out = {}
    record = {}
    for i, (name, n) in enumerate(PARTS.items()):
        rows = [x for x in all_rows[name] if x['uploader_hash'] not in used and x['id'] not in bad_ids]
        for j in range(64):
            seed = 2026121402 + 1000*i + j
            groups = (choose(rows, set(map(tuple, ex['training_pairs'])), used, n, seed)
                      if name == 'repeat' else distinct(rows, n, seed))
            if groups is not None:
                break
        else:
            raise RuntimeError(f'No allocation for {name}')
        sets = {r['uploader_hash'] for g in groups for r in g}
        assert not used & sets and len(sets) == 4*n
        used.update(sets)
        out[name] = groups
        record[name] = dict(seed=seed, groups=n, candidates=len(rows),
            available=len({r['uploader_hash'] for r in rows}),
            digest=digest(json.dumps(rows, sort_keys=True).encode()),
            counts=dict(collections.Counter(r['target'] for g in groups for r in g)))
        print(name, record[name], flush=True)
    return dict(parts=out, selection=record)


if __name__ == '__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    selected = allocate()
    if '--freeze' in sys.argv:
        freeze(A/'reserve.json', selected)
