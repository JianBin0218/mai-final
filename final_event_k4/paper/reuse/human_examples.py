"""Reconstruct the 198 natural recording examples actually used in both analyses."""
from pathlib import Path
import gzip,json,itertools
import numpy as np
from first import A,S
from design import read,sha
from measures import pred
from crowd_report import arms
import open_report as words
import crowd_design


def sources():
    meta=read(A/'crowd.json')
    prompt=read(A/'open_prompts.json')
    refs=read(A/'open_references.json')['answers']
    swap=meta['swaps']
    keys=sorted(swap)
    assert len(keys)==198
    rows=[]
    for c in sorted(meta['recordings'],key=lambda r:r['key']):
        k=c['key']
        if k not in swap:continue
        assert c['balanced'] and swap[swap[k]]==k and k!=swap[k]
        assert c['stems']==prompt[k]['initial']
        cases=[[i,j,l] for i,j,l in itertools.permutations(range(4),3) if c['bits'][j] and not c['bits'][l]]
        cases=[cases[2*i:2*i+2] for i in range(4)]
        assert all(len(pair)==2 and a[0]==b[0]==i for i,pair in enumerate(cases) for a,b in [pair])
        path=Path(c['path']).relative_to('final_event_k4')
        assert str(path).startswith('cache/reuse/crowd/audio/') and '..' not in path.parts
        rows.append(dict(key=k,sec=round(c['duration'],2),bits=c['bits'],pairs=cases,other=keys.index(swap[k]),
                         old=c['earlier'],stem=c['stems'],questions=prompt[k]['questions'],refs=refs[k],
                         path='../../'+str(path)))
    assert [r['key'] for r in rows]==keys and sum(r['old'] for r in rows)==131
    return rows


def binary(v):
    # Layout is the last dimension of a prediction. One byte per initial query.
    # Bits 2*j and 2*j+1 are the decisions on j, with yes first and last.
    y=pred(v)
    assert y.shape[1:]==(4,4,2)
    packed=np.sum(y.reshape(len(y),4,8)*(1<<np.arange(8)),axis=-1)
    assert np.array_equal(y.reshape(len(y),4,8),((packed[...,None]>>np.arange(8))&1)!=0)
    return packed.tolist()


def binary_check(b,c):
    # Independent reconstruction using the same indices and masks as the browser.
    return np.mean([((mask[i]>>(2*j+layout))&1)==1 and ((mask[i]>>(2*l+layout))&1)==0
               for mask in b for layout in (0,1) for pair in c['pairs'] for i,j,l in pair])


def outcomes(m,items):
    root=A/m
    info=read(root/'crowd_results.json')
    bp=info['subsets']['primary']
    rule=info['policy']
    wp=read(root/'open_results.json')['subsets']['primary']
    assert wp['questions']==396 and bp['n']==len(items) and bp['policy']==rule
    binary_info={p:read(root/('crowd_'+p)/'complete.json') for p in ('encode','decode')}
    assert info['stamp']==binary_info['encode']['stamp']==binary_info['decode']['stamp']==crowd_design.stamp()
    assert binary_info['encode']['archive']==binary_info['decode']['archive']
    _,swaps,observations=words.rows(m,words.stamp(),False)
    generations={v['key']:v['outputs'] for v in observations}
    output=[]
    # Keep the short generation itself and the score from the published normalizer.
    for c in items:
        k=c['key']
        packet=binary_info['encode']['archive'][k]
        data={}
        for p,r in binary_info.items():
            f=root/('crowd_'+p)/(k+'.json.gz')
            assert sha(f)==r['files'][f.name]
            z=json.loads(gzip.decompress(f.read_bytes()))
            assert z['packet']==packet and z['key']==k and z['stamp']==info['stamp']
            if p=='decode':assert z['other']==swaps[k]==items[c['other']]['key']
            data[p]=z['scores']
        bs=arms(data['encode'],data['decode'])
        scene={name:binary(bs[name]) for name in ('matched',rule,'swap_'+rule,'text','full')}
        raw=generations[k]
        opened={}
        for name in ('matched','direct','swap_direct','rebind','full','text'):
            opened[name]=[[v['text'],int(words.score(v,c['refs'][j%2],raw['full'][j%2])['any'])]
                          for j,v in enumerate(raw[name])]
        output.append(dict(packet=packet[:16],yn=scene,word=opened))
    for k in output[0]['yn']:
        recomputed=[binary_check(response['yn'][k],c) for response,c in zip(output,items,strict=True)]
        assert np.isclose(100*np.mean(recomputed),bp['summary'][k]['redirect_pair']['mean']),k
    for k in output[0]['word']:
        recomputed=[int(ok) for v in output for _,ok in v['word'][k]]
        assert np.isclose(100*np.mean(recomputed),wp['summary'][k]['any']['mean']),k

    def change(table,name,metric):
        vals=table['contrasts'][name+'-matched'][metric]
        return dict(before=round(table['summary']['matched'][metric]['mean'],5),
                    after=round(table['summary'][name][metric]['mean'],5),
                    change=[round(v,5) for v in (vals['mean'],*vals['groups'])],
                    passed=table['tests'][name]['groups']['passed'])
    return dict(cases=output,paired=change(bp,rule,'redirect_pair'),open=change(wp,'direct','any'))


def attach(payload):
    assert not payload['pilot']
    from natural_examples import build
    rows=payload['human']=sources()
    for m,values in payload['models'].items():
        values['human']=outcomes(m,rows)
        values['human']['additional']=build(m,rows,values['human']['cases'])
    # The MIT notice travels with questions and references in the standalone HTML.
    license_text=(S.parents[2]/'phase2/a-final-v1/LICENSE-Clotho-AQA.txt').read_text()
    assert 'Tampere University' in license_text
    payload['attribution']=license_text
