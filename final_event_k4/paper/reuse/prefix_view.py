"""Auditable display of the 128 development packet schedules and paired reconstruction errors."""
from first import A, D, MODELS
from prefix_tables import example, digest, read


def attach(db):
    clips=[x for g in read(D/'mixtures.json')['FSD'][:32] for x in g['clips'][::2]]
    data=read(A/'progress_dev.json')
    certificate=read(A/'plane_certificate.json')
    assert certificate['source']==digest(A/'progress_dev.json')
    for m in MODELS:
        obj=data['models'][m]
        assert obj['source']==digest(A/m/'progress_errors.json')
        proof=certificate['models'][m]
        assert proof['headers']==digest(A/m/'plane_headers.json')
        out=[]
        checked=0
        for i,((raw,row),clip) in enumerate(zip(example(m),clips,strict=True)):
            a=raw['adaptive']
            assert i==row['index']==raw['index'] and row['wave']==clip['wave']
            assert a['sha']==row['full'] and a['relative']==row['loss']
            assert a['bytes']==db['models'][m]['bytes']
            assert all(y['inverse']==row['full'] for y in row['formats'].values())
            bits=a['right']
            h=a['left'][0]-bits[0]
            assert all(c-b==h for c,b in zip(a['left'],bits,strict=True))
            assert len(bits)==a['rank'] and row['schedule']['1']['bits']==bits
            steps=[]
            prev=[0]*len(bits)
            for d in ('8','4','2'):
                z=row['schedule'][d]
                planes,whole=(row['formats'][k]['budgets'][d] for k in ('planes','whole'))
                assert planes['cost']==whole['cost']==row['fresh'][d]['cost']==a['bytes']//int(d)
                assert z['bits']==planes['widths']
                assert all(p<=w<=b and v in (0,b) for p,w,b,v in zip(prev,z['bits'],bits,whole['widths'],strict=True))
                assert z['units']==z['ceiling']
                checked+=1
                prev=z['bits']
                steps.append(dict(planes=prev,whole=whole['widths'],
                       loss=[round(100*x['error'],5) for x in (planes,whole,row['fresh'][d])]))
            steps.append(dict(planes=bits,whole=bits,loss=[round(100*row['loss'],5)]*3))
            out.append(dict(id=row['full'][:12],wave=row['wave'][:12],h=h,k=a['axes'],t=a['frames'],steps=steps))
        assert len(out)==128 and checked==proof['checks']==proof['equal']==384
        means=[]
        for j in range(4):
            means.append([round(sum(r['steps'][j]['loss'][i] for r in out)/128,5) for i in range(3)])
            if j<3:
                err=obj['means'][str(8>>j)]['loss']
                assert all(abs(v-100*err[k])<.00002 for v,k in zip(means[-1],('planes','whole','fresh')))
        db['models'][m]['prefix']=dict(rows=out,means=means)
