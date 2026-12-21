"""Fit a basis for each key and value projection on the original training waveforms."""
import sys,os,time,numpy as np,torch
from worker import A,C,D,K
from sources import sha,save,read
from slot_codec import fit_rows,rank,encode,decode,to_bank
from pathlib import Path


def fit(m,method):
    t=time.perf_counter()
    src=C/'short'/m/method
    out=A/m/'short'/method
    meta=read(src/'train/complete.json')
    assert sha(src/'train/complete.json')==sha(out/'train.json')
    assert meta['stage']=='train' and meta['model']==m and meta['method']==method
    bank=src/'basis.npz'
    L,d,h=meta['layers'],meta['width'],meta['heads']
    r=rank(d,L,4)
    assert meta['dimensions']==128 and r==256
    inputs=[]
    train=read(D/'training.json')
    for i,row in enumerate(train):
        source=src/'train'/f'{i}.npy'
        rec=meta['features'][str(i)]
        assert row['path']==rec['path'] and sha(Path(row['path']))==rec['wave'] and sha(source)==rec['sha']
        x=np.load(source,allow_pickle=False)
        assert x.shape==(2*L,4,128*h) and x.dtype==np.float32
        inputs.append(x)
    assert len(inputs)==192
    data=np.stack(inputs,1)
    del inputs
    coeffs=[]
    reports=[]
    for j,block in enumerate(data):
        params,report=fit_rows(block,r)
        coeffs.append(params)
        reports.append(report)
        if (j+1)%8==0:print(m,method,'blocks',j+1,report,'elapsed',round(time.perf_counter()-t,2),flush=True)
    del data
    state=to_bank(coeffs,'cpu')
    del coeffs
    with bank.with_suffix('.part').open('wb') as handle:
        np.savez(handle,**{k:v.numpy() for k,v in state.items()})
    bank.with_suffix('.part').replace(bank)
    summary=dict(model=m,method=method,train=sha(out/'train.json'),rank=r,basis=sha(bank),bytes=bank.stat().st_size,
         fit=sha(A/'slot_fit.py'),code=sha(A/'slot_codec.py'),blocks=reports,dev=sha(out/'dev.json'))
    dev=read(src/'dev/complete.json')
    assert dev==read(out/'dev.json') and dev['programs']==meta['programs']
    for bits in (4,8):
        target=src/f'dev{bits}.npy'
        arrays=[]
        errors=[]
        for i in range(128):
            item=dev['features'][str(i)]
            file=src/'dev'/f'{i}.npy'
            assert sha(file)==item['sha']
            x=torch.from_numpy(np.load(file,allow_pickle=False)).view(L,2,4,h,128).transpose(2,3)
            b=encode(x,item['length'],d,state,bits)
            z,n=decode(b,d,state,bits)
            assert n==item['length'] and torch.isfinite(z).all() and len(b)==d*8
            arrays.append(b.numpy())
            errors.append(float((z-x).norm()/x.norm()))
        with target.open('wb') as f:np.save(f,np.stack(arrays),allow_pickle=False)
        summary[str(bits)]=dict(sha=sha(target),mean_relative_error=float(np.mean(errors)))
        print(m,method,bits,summary[str(bits)],flush=True)
    save(out/'basis.json',summary)


if __name__=='__main__':
    assert os.sched_getaffinity(0)<=set(range(4)) and not torch.cuda.is_available()
    fit(*sys.argv[1:])
