"""Restore or audit this study's audio without requiring the prior project directories."""
import argparse
import io
import os
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import soundfile as sf

import fetch
import render
from domestic_audio import audio_paths
from sources import C, D, K, digest, read, sha
from verify_inputs import verify_inputs


def persist(path, data, expected, verify):
    assert digest(data) == expected, path
    if not path.exists() and not verify:
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix('.part')
        part.write_bytes(data)
        part.replace(path)
    assert sha(path) == expected, path


def training(verify, local):
    base = read(K/'audit.json')['revision']
    groups = read(K/'groups.json')['train']
    expected = read(K/'waveform_sha256.json')['esc']
    count = set()
    for clip in read(D/'training.json'):
        sources = []
        for j in clip['slots']:
            info = groups[clip['group']][j]
            name = info['filename']
            assert Path(name).name == name
            file = K / 'sources' / name
            if file.is_file() or verify:
                assert sha(file) == info['sha256']
            else:
                if local and (local/name).exists():
                    b = (local/name).read_bytes()
                else:
                    with urlopen(f'{base}/audio/{name}', timeout=120) as f:
                        b = f.read()
                persist(file, b, info['sha256'], False)
            x, sr = sf.read(file, dtype='float32')
            assert sr == 44100 and x.shape == (220500,)
            sources.append(x * (0.9 / np.abs(x).max()))
            count.add(name)
        a, b = sources
        combined = np.concatenate((a, np.zeros(11025, dtype='float32'), b))
        buf = io.BytesIO()
        sf.write(buf, combined, 44100, format='WAV', subtype='PCM_16')
        persist(Path(clip['path']), buf.getvalue(), expected[clip['path']], verify)
    assert len(count) == 192
    print('Training sources and rendered clips reproduce all 192 file hashes')


def controlled(verify):
    if not verify:
        fetch.main()
    render.main()  # --verify is passed through. Every PCM sample is checked.


def domestic(verify):
    lines = [Path(c['path']) for g in read(D/'domestic_sources.json')['groups'] for c in g]
    if not verify:
        audio_paths([p.name for p in lines])
    expected = read(D/'domestic_audio.json')['items']
    for p in lines:
        assert p.parent == C/'domestic'
        assert sha(p) == expected[p.name]['wave']
        assert render.fingerprint(p) == expected[p.name]['pcm']
    assert len(lines) == len(expected) == 128
    print('All original domestic recordings verified')


def main():
    assert __debug__ and len(os.sched_getaffinity(0)) <= 4
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true', help='Check local audio without downloading anything')
    parser.add_argument('--training-sources', type=Path, help='Optional folder of original ESC-50 files')
    parser.add_argument('part', nargs='?', choices=('all','training','controlled','domestic'), default='all')
    args = parser.parse_args()
    verify_inputs()
    if args.part in ('training','all'):
        training(args.verify, args.training_sources)
    if args.part in ('controlled','all'):
        controlled(args.verify)
    if args.part in ('domestic','all'):
        domestic(args.verify)


if __name__ == '__main__':
    main()
