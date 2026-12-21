"""Development statistics, shared by the later verification of independent quartets."""
import os
import sys
import json
import gzip
import numpy as np
from worker import A,C
from sources import sha,save,read
from design import locked,SEEDS,groups
from controls_report import mainstudy as study
from metrics import independent,summarize,check_inputs
from integrity import record
import adaptive as ad

CODES = ('frame','uniform','adaptive','opus')
FIELDS = ('redirect_pair','match_pair','redirect','match','both_correct','agree_rewrite')
DEV = 16


def setup(m):
    names = ('adaptive.py','adaptive_report.py','adaptive_pilot.py','packet_opus.py',
             'test_adaptive.py','ADAPTIVE.md')
    return dict(model=m,lock=locked(),method=read(A/'lock.json')['choices'][m]['method'],
                code={n:sha(A/n) for n in names},groups=DEV)


def cases():
    for key,clips in groups():
        if key.startswith('unseen-') and clips[0]['group']<DEV:
            check_inputs(clips[::2],'seq')
            yield key,clips[::2]


def verify_packet(raw,m,key):
    d = 4096 if m=='qwen' else 3584
    t = 256 if m=='qwen' else 51
    assert len(raw)==8*d
    if key=='opus':
        assert int.from_bytes(raw[:4],'little')==164000
    elif key=='frame':
        assert record(np.frombuffer(raw,dtype=np.uint8),d)[0]['frames']==t
    else:
        a = ad.layout(raw,d)[0]
        assert a['frames']==t
        assert (a['left']==a['right'])==(key=='uniform')


def values(m,rows,keys=CODES):
    assert len(rows)==4
    out = {}
    for k in ['matched',*keys]+(['full'] if m=='dasheng' else []):
        v = np.stack([r[k] for r in rows]).swapaxes(0,1)
        if k=='matched':
            assert v.shape==(len(SEEDS),4,4,4,2,2)
            out[k] = v
        else:
            assert v.shape==(len(SEEDS) if m=='qwen' else 1,4,4,2,2)
            out[k] = independent(v)
        assert np.isfinite(v).all()
    idx = np.arange(4)
    out['rewrite'] = independent(out['matched'][:,:,idx,idx])
    result = {}
    for k,v in out.items():
        u = summarize(v,out['rewrite'])
        result[k] = {f:u[f] for f in FIELDS}
        if k!='matched':
            assert np.array_equal(u['match_pair'],u['redirect_pair']) and np.all(u['S']==0)
    assert np.array_equal(result['matched']['match_pair'],result['rewrite']['redirect_pair'])
    return result


def estimate(rows,mc,keys=CODES):
    n = len(rows)
    draws = study.Draws(n,mc)
    table = {k:{f:np.stack([z[k][f] for z in rows]) for f in FIELDS} for k in rows[0]}
    summary = {k:{f:draws.estimate(v) for f,v in vals.items()} for k,vals in table.items()}
    pairs = [(k,'matched') for k in table if k!='matched']
    pairs.extend(('adaptive',k) for k in keys if k!='adaptive')
    pairs.extend((k,'rewrite') for k in keys)
    if 'full' in table:
        pairs.extend((k,'full') for k in keys)
    diffs = {a+'-'+b:{f:draws.estimate(table[a][f]-table[b][f]) for f in FIELDS} for a,b in pairs}
    tests = {k:{x:study.decision(summary,diffs,k,x) for x in ('groups','crossed')} for k in keys}
    return dict(n=n,summary=summary,contrasts=diffs,tests=tests)


def pilot(m,cache):
    folder = A/m/'adaptive_dev'
    meta = read(folder/'complete.json')
    assert meta['job']==setup(m) and len(meta['files'])==DEV
    stat = []
    for key,clips in cases():
        path = folder/(key+'.json.gz')
        assert sha(path)==meta['files'][path.name]
        entry = json.loads(gzip.decompress(path.read_bytes()))
        assert entry['job']==meta['job'] and entry['key']==key
        assert [r['source'] for r in entry['clips']]==[c['wave'] for c in clips]
        if cache:
            p = C/'adaptive_dev'/m/(key+'.npz')
            assert sha(p)==entry['packets']
            with np.load(p,allow_pickle=False) as f:
                assert set(f.files)==set(CODES)
                for k in CODES:
                    assert len(f[k])==4 and f[k].dtype==np.uint8
                    for raw in f[k]:
                        verify_packet(raw.tobytes(),m,k)
        stat.append(values(m,[r['answers'] for r in entry['clips']]))
    assert len(stat)==DEV
    result = estimate(stat,read(A/'lock.json')['bootstrap'])
    summary = result['summary']
    pairs = {k:round(v['match_pair']['mean'],3) for k,v in summary.items()}
    for key in ('adaptive-frame','adaptive-uniform','adaptive-opus','adaptive-matched'):
        u = result['contrasts'][key]['match_pair']
        print(m,key,round(u['mean'],3),np.round(u['groups'],3))
    go = (summary['adaptive']['match_pair']['mean']>=summary['matched']['match_pair']['mean']-5.
          and summary['adaptive']['match_pair']['mean']>summary['frame']['match_pair']['mean'])
    print(m,'original pairs',pairs,'advance',go)
    save(A/m/'adaptive_development.json', dict(model=m,manifest=sha(folder/'complete.json'),
             expand=go,**result))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    for m in ('qwen','dasheng'):
        pilot(m,'--cache' in sys.argv)
