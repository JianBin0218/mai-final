"""Pack all unedited, full audio and original intervention choices into an offline HTML file."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path


P = Path(__file__).resolve().parent
K = P.parents[1]
D = K/'coupling'
MODELS = ['qwen','dasheng']
ARMS = ['matched','agree','balanced','oppose','blind']
SEEDS = [17,23,41,53,67,79]


def read(path):
    return json.loads(path.read_text())


def pack(rows):
    # 32 yes bits in writer/target/layout order plus a separate tie mask.
    yes = ties = 0
    for w in range(4):
        for t in range(4):
            for o in (0,1):
                a,b = rows[w][t][o]
                bit = 1 << (8*w+2*t+o)
                yes |= bit if ((a>=b) == (o==0)) else 0
                ties |= bit if a==b else 0
    return f'{yes:08x}'+(f'{ties:08x}' if ties else '')


def compress(clip):
    keep = []
    for seed in SEEDS:
        for arm in ARMS:
            state = clip['policy'][arm][SEEDS.index(seed)]
            assert state['seed']==seed
            keep.append(pack(state['core']))
    for state in clip['ref']:
        assert state['seed']==SEEDS[(len(keep)-30)//3]
        for i in range(3):
            keep.append(pack([v[i] for v in state['core']]))
    keep.append(pack([clip['full'][0]]*4))
    assert len(keep)==40
    return keep


def load():
    mix, source = read(D/'mixtures.json'), read(D/'sources.json')
    sets = {}
    checks = {}
    whole = {}
    for m in MODELS:
        checks[m] = read(D/m/'test/complete.json')
        whole[m] = read(D/m/'summary.json')['datasets']
    counts = read(D/'counts.json')
    for tag,total in [('FSD',64),('ESC',16)]:
        tally = Counter()
        groups = []
        for g in range(total):
            meta = source[tag][g]
            spec = mix[tag][g]['clips']
            archive = []
            for m in MODELS:
                path = D/m/'test'/f'{tag}-{g:02d}.json.gz'
                assert hashlib.sha256(path.read_bytes()).hexdigest()==checks[m]['files'][path.name]
                data = json.loads(gzip.decompress(path.read_bytes()))
                assert (data['model'],data['tag'],data['group']) == (m,tag,g)
                assert [c['path'] for c in data['clips']]==[c['path'] for c in spec]
                archive.append(data['clips'])
            sounds = [r['target'].replace('_',' ') for r in meta]
            clips = []
            for j,entry in enumerate(spec):
                a,b = entry['slots']
                assert j == 4*a+2*(b-2)+(entry['timing']=='overlap')
                codes = [compress(block[j]) for block in archive]
                for m,packed in zip(MODELS,codes):
                    for idx,code in enumerate(packed):
                        if idx<30:
                            arm = ARMS[idx%5]
                        elif idx in (30,33,36):
                            arm = 'reference'
                        else:
                            continue
                        bits = int(code[:8],16)
                        for pos,ts in [(a,(2,3)),(b,(0,1))]:
                            for order in [0,1]:
                                def n(w):
                                    return sum((bits>>(8*w+2*t+order))&1 for t in ts)
                                key = (m,entry['timing'],arm)
                                gap = n(pos)-n(pos^1)
                                tally[key,'n']+=1
                                tally[key,'F']+=int(gap==2)
                                tally[key,'R']+=int(gap==-2)
                filename = Path(entry['path']).name
                assert filename==f"{tag}-{g:02d}-{a}{b}-{entry['timing']}.wav"
                clips.append([filename,entry['wave'],*codes])
            groups.append(dict(names=sounds,stems=spec[0]['stems'],ids=[r['id'] for r in meta],clips=clips))
        stats = {}
        for m in MODELS:
            for t in ('seq','overlap'):
                stack = []
                for arm in [*ARMS,'reference']:
                    count = counts[m][tag+'_'+t][arm]
                    assert all(tally[(m,t,arm),k]==count[k] for k in ('n','F','R'))
                    value = whole[m][tag][t]['est'][arm]['S']
                    assert abs((count['F']-count['R'])/count['n']-value[0]) < 1.e-8
                    stack.append([*value[:3], count['F'], count['R'], count['n']])
                stats[m+'_'+t] = stack
        sets[tag] = dict(groups=groups,summary=stats)
    return sets


def create(data):
    raw = json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    template = (P/'explorer_template.html').read_text()
    assert template.count('__PAYLOAD__')==1
    dest = P/'explorer.html'
    tmp = dest.with_suffix('.part')
    tmp.write_text(template.replace('__PAYLOAD__',raw))
    tmp.replace(dest)
    print('Offline case explorer',len(data['FSD']['groups'])+len(data['ESC']['groups']),
          'source groups, bytes',dest.stat().st_size)


if __name__=='__main__':
    assert __debug__
    create(load())
