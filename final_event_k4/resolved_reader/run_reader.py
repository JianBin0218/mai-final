"""Compare just the current acoustic question while preserving each policy's own history."""
import csv
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import torch

D = Path('final_event_k4/resolved_reader')
PARENT = D.parent / 'topic_tracker'
sys.path.insert(0, str(PARENT.resolve()))
# The Voxtral adapter imports its own module named score when loading its weights.
spec = importlib.util.spec_from_file_location('topic_tracker_experiment', PARENT / 'score.py')
parent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)
from tracker import Tracker
from common import SEEDS, read, save, sha, transcript
from routing import Router, unpack
from evaluate import old, save_rows
reader = parent.reader


def fingerprint(model):
    seals = read(PARENT / 'frozen.json')
    assert all(sha(Path(path)) == digest for path, digest in seals.items())
    prior = read(PARENT / model / 'audit.json')
    assert prior['stamp'] == hashlib.sha256(json.dumps(seals, sort_keys=True).encode()).hexdigest()
    assert all(sha(PARENT / model / f) == digest for f, digest in prior['hashes'].items())
    paths = [PARENT / 'frozen.json', PARENT / model / 'audit.json', D / 'protocol.txt',
             D / 'run_reader.py', D.parent / 'opus_confirm/experiment.py']
    return {str(p): sha(p) for p in paths}


def run_clip(model, x, router, clip, headers, blob, index):
    rows = []
    observations = {}
    matched = []
    for seed_index, seed in enumerate(SEEDS):
        packet = bytes.fromhex(headers[str(seed)]) + clip['writer'].encode() + b'\0' + blob
        assert len(packet) <= 24576
        margin, source, _ = unpack(packet)
        arms = ('verbatim', 'resolved') if (index + seed_index) % 2 == 0 else ('resolved', 'verbatim')
        for position, arm in enumerate(arms):
            features = None
            state = None
            history = [(source, int(margin > 0))]
            for turn_index, turn in enumerate(clip['turns']):
                user_query = turn['question']
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                margin, source, data = unpack(packet)
                if state is None:
                    state = Tracker()
                    state.observe(*history[0])
                standalone, _, label, neg, _, _ = state.resolve(user_query)
                branch = router.decide(source, standalone, margin, seed)[0]
                query = standalone if arm == 'resolved' else user_query
                encoded = False
                if branch == 'audio':
                    prompt = transcript(history, query)
                    if features is None:
                        features = old.get_features(x, model, data)
                        encoded = True
                    answer = reader.acoustic(x, features, prompt)
                else:
                    answer = int((margin > 0) ^ (branch == 'opposite'))
                state.observe(user_query, answer)
                history.append((user_query, answer))
                torch.cuda.synchronize()
                ms = (time.perf_counter_ns() - start) / 1e6

                b_followup = turn['context'] and turn['role'] == 1
                if branch == 'audio':
                    assert observations.setdefault(prompt, answer) == answer
                    if arm == 'verbatim' and b_followup:
                        matched.append((len(rows), transcript(history[:-1], standalone)))
                role = turn['role']
                truth = None
                if role is not None and turn['invert'] is not None:
                    truth = clip['bits'][role] ^ turn['invert']
                rows.append(dict(id=clip['id'], group=clip['group'], seed=seed, arm=arm,
                    position=position, turn=turn_index, kind=turn['kind'], context=turn['context'],
                    role=role, truth=truth, query=user_query, standalone=standalone,
                    acoustic_query=query if branch=='audio' else None,
                    history_answers=''.join(str(a) for _,a in history[:-1]), branch=branch,
                    label=label, neg=neg, answer=answer, ms=ms, encoded=int(encoded),
                    matched_resolved=None))
    # This diagnostic runs after all six timed dialogues for this clip.
    features = None
    for row_index, prompt in matched:
        if prompt not in observations:
            if features is None:
                features = old.get_features(x, model, blob)
            observations[prompt] = reader.acoustic(x, features, prompt)
        rows[row_index]['matched_resolved'] = observations[prompt]
    return rows


@torch.inference_mode()
def main(model):
    old.configure()
    inputs = fingerprint(model)
    stamp = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    folder = D / model
    folder.mkdir(exist_ok=True)
    cache = D.parent / 'cache/resolved_reader' / stamp / model
    cache.mkdir(parents=True, exist_ok=True)
    clips = read(PARENT / 'manifest.json')
    streams = read(PARENT / 'streams.json')
    headers = read(PARENT / model / 'headers.json')
    with (PARENT / model / 'scores.csv').open() as f:
        prior = {(r['id'],int(r['seed']),int(r['turn'])): r for r in csv.DictReader(f) if r['arm']=='tracker'}
    x = old.get_model(model)
    router = Router(read(D.parent / 'adaptive_route/weights.json'), model)
    warm = read(D.parent / 'clips.json')['train'][0]
    reader.acoustic(x, x.audio(warm['path']), 'Is there music?')
    results = []
    cards = set()
    for index, clip in enumerate(clips):
        cid = clip['id']
        part = cache / (cid + '.json')
        if not part.exists():
            blob = (old.CACHE / 'streams' / (cid+'-split.ogg')).read_bytes()
            assert old.sha(blob) == streams[cid]['split']['sha256']
            rows = run_clip(model, x, router, clip, headers[cid], blob, index)
            save(part, dict(rows=rows, gpu=os.environ['CUDA_VISIBLE_DEVICES']))
        batch = read(part)
        for r in batch['rows']:
            ref = prior[cid,r['seed'],r['turn']]
            assert (r['standalone'],r['branch']) == (ref['standalone'],ref['branch']), (cid,r)
            if r['arm']=='verbatim':
                assert r['answer'] == int(ref['answer']), (cid,r)
        cards.add(batch['gpu'])
        results.extend(batch['rows'])
    save_rows(folder/'scores.csv', results)
    save(folder/'audit.json', dict(inputs=inputs, rows=len(results), devices=sorted(cards),
        scores_sha256=sha(folder/'scores.csv'), original_arm_reproduced=len(results)//2))
    print(model, len(results), 'timed turns verified', flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
