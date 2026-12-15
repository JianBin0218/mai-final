"""Make a small, offline poster companion. Standard library, no audio or model."""
from pathlib import Path
import gzip
import hashlib
import io
import json
import os
import runpy
import sys
from fractions import Fraction
import zipfile

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
RUN = PAPER.parents[1]/'reuse'
ROOT = PAPER.parents[2]
NAME = 'audio-memory-tour.zip'
ASSETS = ('article.pdf','reuse.pdf','poster.pdf','explorer.html')


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def archive_masks(m, data, report, groups, clips):
    """Check every saved decision needed for the portable sensitivity analysis."""
    sources = {}
    for stage in ('encode', 'decode'):
        path = RUN/m/stage/'complete.json'
        assert sha(path.read_bytes()) == report['input'][stage]
        sources[stage] = read(path)
    lock = sha((RUN/'lock.json').read_bytes())
    assert lock == report['lock']

    def binary(logits, order):
        a, b = logits[order]
        return int((a >= b) if order == 0 else (b > a))

    n = 0
    for i, (mask, group, mixtures) in enumerate(zip(data['mask'], groups, clips, strict=True)):
        key = f'familiar-{i:02d}'
        records = []
        for stage, index in sources.items():
            file = key+'.json.gz'
            raw = (RUN/m/stage/file).read_bytes()
            assert sha(raw) == index['files'][file]
            log = json.loads(gzip.decompress(raw))
            assert (log['lock'], log['stage'], log['model'], log['key']) == (lock, stage, m, key)
            assert log['packets'] == index['records'][key+'.npz'] == sources['encode']['records'][key+'.npz']
            records.append(log['clips'][::2])
        for j, (old, new, clip) in enumerate(zip(*records, mixtures['clips'][::2], strict=True)):
            assert clip['timing'] == 'seq' and group['q'] == clip['stems']
            assert clip['wave'] == old['wave'] and group['wav'][j] == old['wave'][:12]
            assert clip['slots'] == [j//2, 2+j%2]
            assert clip['bits'] == [int(k in clip['slots']) for k in range(4)]
            for order in (0, 1):
                for method, scores in enumerate((old['matched'], new['cross'])):
                    assert len(scores) == 6
                    for h, trials in enumerate(scores):
                        assert len(trials) == 4 and all(len(r) == 4 for r in trials)
                        answers = [binary(logits, order) for r in trials for logits in r]
                        assert sum(x << bit for bit,x in enumerate(answers)) == mask[method][h][j][order]
                        n += len(answers)
                answers = [binary(logits, order) for logits in new['q4_direct']]
                assert len(answers) == 4
                assert sum(x << bit for bit,x in enumerate(answers))*0x1111 == mask[2][0][j][order]
                n += len(answers)
    assert n == 80 * 4 * 2 * (6*16*2 + 4)
    return n


def endpoints(model, base, policy, certificate, quick):
    """Associate each full empirical interval with its published simulation."""
    assert certificate['method'] == policy
    change = base['contrasts'][policy+'-matched']
    reported = {'transfer': change['redirect_pair'], 'retention': change['match_pair'],
                'single': base['summary'][policy]['redirect'],
                'timing': base['contrasts']['rebind-q4_early']['redirect_pair']}
    result = {}
    for name, observed in certificate['outcomes'].items():
        check = observed.copy()
        if name in reported:
            check.pop('crossed')
        assert check == quick['outcomes'][name]
        if name not in reported:
            continue
        official = reported[name]
        assert abs(official['mean'] - observed['mean']) < 1.e-10
        result[name] = {}
        for label in ('groups', 'crossed'):
            a = observed[label]
            assert all(float(Fraction(q)) == x for x,q in zip(a['interval'], a['ratio'], strict=True))
            lo, hi = a['interval']
            assert lo <= hi
            if name != 'timing':
                decide = {'transfer': lo > 0, 'retention': lo >= -5, 'single': lo > 50}
                assert a['passed'] == decide[name]
            result[name][label] = [official[label][0], lo]
    for label in ('groups', 'crossed'):
        passed = all(certificate['outcomes'][k][label]['passed'] for k in ('transfer', 'retention', 'single'))
        assert certificate['decision'][label] == passed == base['tests']['policy'][label]['passed']
    print(model, 'largest change in a lower endpoint across all four comparisons',
          max(abs(a-b) for row in result.values() for a,b in row.values()))
    return result


def evidence(html):
    exact = runpy.run_path(str(HERE/'exact.py'))
    exact['self_test']()
    quick = exact['report'](html, False)
    saved = read(HERE/'exact.json')
    assert saved['explorer_sha256'] == sha(html)
    assert saved['ordered_draws'] == {'groups': str(80**80), 'crossed': str(80**80*6**6)}
    for k in ('condition', 'quartets', 'fits'):
        assert saved[k] == quick[k]
    db = exact['decode'](html)
    clips = read(RUN/'rendered.json')['familiar']
    a = db['groups'][0]
    assert a['q']==['Can you hear someone laughing?', 'Can you hear a train?',
                    'Can you hear typing on a keyboard?', 'Can you hear an engine running?']
    assert a['bars'][0][:105] == a['bars'][1][:105] and all(len(v)==205 for v in a['bars'])
    assert set(db['models']) == {'qwen','dasheng'}
    result = dict(seeds=db['seeds'],bars=a['bars'][:2],titles=a['q'],hashes=a['wav'][:2],models={})
    checks = 0
    for m,model in db['models'].items():
        report = read(RUN/m/'results.json')
        base = report['conditions']['familiar_seq']
        checks += archive_masks(m, model, report, db['groups'], clips)
        audit = endpoints(m, base, model['method'], saved['models'][m], quick['models'][m])
        def summary(name):
            v = base['summary'][name]['redirect_pair']
            assert abs(v['mean']-model['scores'][name]['redirect_pair'][0])<.00001
            return v['mean']
        def difference(key,metric='redirect_pair'):
            v = base['contrasts'][key][metric]
            return [v['mean'],*v['groups']]
        policy = model['method']
        result['models'][m] = dict(name=model['name'],kb=model['bytes']//1024,policy=policy,
            mask=model['mask'][0],audit=audit,scores=list(map(summary,['matched','q4_early','rebind','direct'])),
            delta=difference('rebind-q4_early'),effect=difference(policy+'-matched'),
            retention=difference(policy+'-matched','match_pair'))
    assert checks == 250880
    print('Recounted',checks,'binary decisions from archived scores')
    return result


def build(page_only=False):
    html = (PAPER/'explorer.html').read_bytes()
    data = evidence(html)
    tpl = (HERE/'start.tpl').read_text()
    assert tpl.count('@@DATA@@')==1
    page = tpl.replace('@@DATA@@',json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c'))
    (HERE/'start.html').write_text(page.replace('@@HOME@@','../'))
    if page_only:
        return
    assets = {k:(PAPER/k).read_bytes() for k in ASSETS}
    assert assets['explorer.html'] == html
    for path in ('EXACT.md', 'exact.py', 'exact.json'):
        assets[path] = (HERE/path).read_bytes()
    assets['LICENSE-Clotho-AQA.txt'] = (ROOT/'phase2/a-final-v1/LICENSE-Clotho-AQA.txt').read_bytes()
    assets['START.html'] = page.replace('@@HOME@@','').encode()
    assert not any(b'data:audio/' in v or b'@@HOME@@' in v for v in assets.values())
    assert all(b'@@DATA@@' not in v for v in assets.values())
    assets['SHA256SUMS'] = ''.join(f'{sha(v)}  {k}\n' for k,v in sorted(assets.items())).encode()
    stream = io.BytesIO()
    with zipfile.ZipFile(stream,'w') as z:
        for name,raw in sorted(assets.items()):
            entry=zipfile.ZipInfo(name,(2026,12,15,0,0,0))
            entry.create_system=3
            entry.external_attr=0o100644<<16
            z.writestr(entry,raw,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    payload=stream.getvalue()
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        assert z.testzip() is None and set(z.namelist())==set(assets)
        for name,raw in assets.items():
            assert z.read(name)==raw
    path=HERE/NAME
    proof={'zip':NAME, 'bytes':len(payload), 'sha256':sha(payload),
           'files':{k:sha(v) for k,v in sorted(assets.items())}}
    path.with_suffix('.part').write_bytes(payload)
    path.with_suffix('.part').replace(path)
    (HERE/'tour.json').write_text(json.dumps(proof,sort_keys=True,indent=2)+'\n')
    print(NAME,len(payload),sha(payload))


if __name__=='__main__':
    assert os.sched_getaffinity(0)<=set(range(4)) and __debug__
    assert sys.argv[1:] in ([], ['--page'])
    build(page_only='--page' in sys.argv)
