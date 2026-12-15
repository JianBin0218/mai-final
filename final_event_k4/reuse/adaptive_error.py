"""Independent development reconstruction error at the input of the frozen LM."""
import sys
import os
from pathlib import Path
import numpy as np
from worker import A, C
from sources import save, sha, read, digest
import adaptive as ad


def qwen(model):
    from safetensors import safe_open
    key = 'multi_modal_projector.linear.'
    table = read(model/'model.safetensors.index.json')['weight_map']
    def tensor(k):
        with safe_open(model/table[key+k],framework='pt',device='cpu') as f:
            return f.get_tensor(key+k).float().numpy()
    return ad.projector(tensor('weight'),tensor('bias'))


def measure(m):
    import torch
    from acoustic import state
    from memory import write_record, unpack
    folder = C/'features'/m/'dev'
    bank = state(m,'cpu')
    info = read(folder/'complete.json')['records']
    assert len(info)==128
    model = Path(os.environ.get('REUSE_QWEN_DIR','/tmp2/b12902071/m_final/model'))
    space = qwen(model) if m=='qwen' else None
    def floats(x):
        return x.bfloat16().float().numpy()
    def norms(x):
        return np.linalg.norm(x,axis=1)
    out = []
    for i in range(128):
        item = info[str(i)]
        f = folder/f'{i}.pt'
        assert sha(f)==item['sha256']
        v = torch.load(f,map_location='cpu',weights_only=True)
        assert v.dtype==torch.bfloat16
        a = v.float().numpy()
        t,d = a.shape
        frame = write_record(v,bank)
        assert len(frame)==8*d
        total = np.sum(a*a,dtype=np.float64)
        def loss(y):
            den = np.maximum(norms(a)*norms(y),1.e-10)
            return dict(relative=float(np.sum((a-y)**2,dtype=np.float64)/total),
                        mean_cos=float(np.mean((a*y).sum(axis=1)/den)))
        row = dict(index=i,source=item['wave'],feature=item['sha256'],frames=t,width=d,
                   frame=dict(sha=digest(frame.numpy().tobytes()),**loss(floats(unpack(frame,bank)))))
        for rule in ('uniform','adaptive'):
            raw = ad.encode(a,space,fixed=rule=='uniform')
            h = ad.layout(raw,d)[0]
            y = floats(torch.from_numpy(ad.decode(raw,space)))
            row[rule] = dict(sha=digest(raw),**loss(y),**h)
        out.append(row)
        if (i+1)%32==0:
            print(m,i+1,'checked',flush=True)
    save(A/m/'adaptive_error_rows.json',dict(model=m,rows=out,code=sha(A/'adaptive.py')))


def report(m,check):
    path = A/m/'adaptive_error_rows.json'
    records = read(path)
    assert records['code']==sha(A/'adaptive.py') and records['model']==m
    rows = records['rows']
    assert len(rows)==len({r['source'] for r in rows})==128
    for i,r in enumerate(rows):
        assert i==r['index']
        if check:
            assert sha(C/f'features/{m}/dev/{i}.pt')==r['feature']
        t,d = r['frames'],r['width']
        for k in ('adaptive','uniform'):
            u = r[k]
            left,right = np.array(u['left']),np.array(u['right'])
            assert t==u['frames'] and 8*d==u['bytes']
            assert len(left)==len(right)==u['rank']
            if k=='uniform':assert np.all((left==3)&(right==3))
            else:assert np.all((left-right)==(1 if m=='qwen' else 3))
            assert 64*d==48+24*u['rank']+left.sum()*t+right.sum()*u['axes']+u['unused_bits']
    summary = {}
    for rule in ('frame','uniform','adaptive'):
        keys = ['relative','mean_cos'] + ([] if rule=='frame' else ['rank','unused_bits'])
        summary[rule] = {key:float(np.mean([r[rule][key] for r in rows])) for key in keys}
        print(m,rule,summary[rule])
    return dict(summary=summary,digest=sha(path),n=len(rows))


if __name__ == '__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    out = {}
    for model in ('qwen','dasheng'):
        if '--measure' in sys.argv:
            measure(model)
        out[model] = report(model,'--check' in sys.argv)
    save(A/'adaptive_errors.json',out)
