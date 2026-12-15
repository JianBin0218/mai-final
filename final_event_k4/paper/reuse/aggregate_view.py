"""Build the interactive view of the lower-endpoint bounds, without any answer key."""
from design import A,read,sha,MODELS


def view(v):
    d=v['tests']
    names=('selective','adaptive','half','frame')
    def entry(b):
        order=('new','old','single')
        return [b['status'],b['forced_slots'],
                *[[round(b[op][k],5) for k in order] for op in ('lower','upper')]]
    def compact(t):
        list_all=t['curve']
        n=v['floor']
        assert list_all[n]==t['disclosed'] and list_all[0]==t['without_score']
        for i,r in enumerate(list_all[:n+1]):
            assert r['old_floor']==i
            if r['status']!='unresolved':assert (r['status']=='pass')==t['full_key']['passed']
            for k,value in t['full_key']['lower'].items():
                assert r['lower'][k]-1e-9<=value<=r['upper'][k]+1e-9
        lo=next((i for i,b in enumerate(list_all[:n+1]) if b['status']!='unresolved'),None)
        extra=t.get('opposite_examples')
        if extra:
            assert t['disclosed']['status']=='unresolved' and len(extra)==2
            assert extra[0]['old_percent']==extra[1]['old_percent'] and extra[0]['passed']!=extra[1]['passed']
        return dict(floor=lo,rates=[entry(b) for b in list_all[:n+1]],
                    opposite=[[e['old_percent'],e['lower']['old']] for e in extra] if extra else None)
    return dict(n=v['n'],limit=v['floor'],models=[[compact(d[k][mode]) for mode in ('groups','crossed')]
               for k in names])


def pooled(d):
    p=d['proof']
    assert d['answer'] and d['one_flip_possible']
    def cell(v):
        assert v['implied']>=v['needed']
        return [v['needed'],int(100*v['implied'])/100]
    return dict(target=p['sufficient_percent'],yes=d['answer'],old=round(d['actual'],3),
                cells={k:cell(v) for k,v in p['cells'].items() if k in
                ('qwen/repeat','qwen/novel','dasheng/repeat','dasheng/novel')})


def attachment():
    # Keep the interactive page self-contained in a pristine repository checkout.
    import base64
    from one_bit_package import build
    return base64.b64encode(build()).decode('ascii')


def attach(payload):
    payload['onebit']=pooled(read(A/'aggregate_check.json'))
    volume=read(A/'key_volume.json')
    assert volume['aggregate']==sha(A/'aggregate_check.json') and volume['slots']==384
    payload['onebit']['log2']=round(volume['log2'],2)
    payload['onebit']['archive']=attachment()
    for m in MODELS:
        info=read(A/m/'aggregate_bounds.json')
        assert info['source']==sha(A/m/'suffix_results.json')
        for k,d in info['conditions'].items():assert d['file']==sha(A/m/('aggregate_'+k+'.json'))
        payload['models'][m]['aggregate']=[view(info['conditions'][k]) for k in ('repeat','novel')]
