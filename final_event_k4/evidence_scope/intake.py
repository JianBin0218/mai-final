"""Verify the AVSD release and count broad candidates before annotation or scoring."""
from hashlib import sha1, sha256
import json
from pathlib import Path
import re

import requests

OUT = Path('final_event_k4/evidence_scope')
CACHE = OUT.parent / 'cache/evidence_scope/avsd'
REPO = 'hudaAlamri/DSTC7-Audio-Visual-Scene-Aware-Dialog-AVSD-Challenge'
REV = '6a5ee8542132ad6634ee02896d7c935b8c447d78'
PREFIX = 'AVSD_Baseline/Baseline/data/charades/'
SOUND = re.compile(r'\b(?:hear|hearing|heard|sound|sounds|noise|noises|audible|audibly|audio|music|silent|silence|speaking|talking)\b', re.I)


def main():
    CACHE.mkdir(exist_ok=True, parents=True)
    listing = requests.get(f'https://api.github.com/repos/{REPO}/git/trees/{REV}',
                           params={'recursive': 1}, timeout=30)
    listing.raise_for_status()
    tree = listing.json()
    assert tree['sha'] == REV
    entries = {x['path']: x for x in tree['tree']}
    digests = {}
    for name in ('CAP.json', 'dict_charades_mapping.json'):
        key = PREFIX + name
        p = CACHE / name
        if not p.exists():
            response = requests.get(f'https://raw.githubusercontent.com/{REPO}/{REV}/{key}', timeout=60)
            response.raise_for_status()
            data = response.content
        else:
            data = p.read_bytes()
        assert sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest() == entries[key]['sha']
        if not p.exists():
            p.write_bytes(data)
        digests[name] = sha256(data).hexdigest()
    dialogues = json.loads((CACHE / 'CAP.json').read_text())
    original = json.loads((CACHE / 'dict_charades_mapping.json').read_text())
    assert len(set(original.values())) == len(original) and set(dialogues) <= set(original.values())
    counts = []
    for turns in dialogues.values():
        assert [t['qa_id'] for t in turns] == list(range(len(turns)))
        counts.append(sum(bool(SOUND.search(t['question'])) for t in turns))
    audit = dict(revision=REV, repository=REPO, sha256=digests, conversations=len(dialogues),
                 turns=sum(map(len, dialogues.values())), broad_sound_candidates=sum(counts),
                 conversations_with_at_least_two_candidates=sum(n >= 2 for n in counts))
    (OUT / 'intake.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(audit)


if __name__ == '__main__':
    main()
