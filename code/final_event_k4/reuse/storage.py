"""Conservative total-storage accounting for an archive with a shared PCA basis."""
from io import BytesIO
import os
import numpy as np
from worker import A
from design import MODELS, read, save, sha, locked
from positions import SIZES
from capacity import DIVISORS
from integrity import record


def break_even(shared,per_example,baseline):
    """Minimum positive integer collection size with total bytes no greater."""
    assert shared>0 and 0<per_example<=baseline
    savings=baseline-per_example
    if not savings:
        return None
    m=(shared+savings-1)//savings
    assert (m-1)*savings<shared<=m*savings
    return m


def entries(model):
    root=A/model
    f=root/'frame_pca.npz'
    info=read(root/'frame_pca.json')
    shared=info['bytes']
    d=info['width']
    t=SIZES[model]
    assert info['sha']==sha(f) and shared==f.stat().st_size
    with np.load(f,allow_pickle=False) as z:
        arrays=dict(z)
    assert set(arrays)=={'center','basis','rms'} and all(v.dtype==np.float32 for v in arrays.values())
    assert arrays['basis'].shape==(d,1056)
    stats={}
    for div in DIVISORS:
        one=8*d//div
        blank=np.zeros(one,dtype=np.uint8)
        blank[-2:]=[t%256,t//256]
        details,_=record(blank,d,div=div)
        rank=details['rank']
        assert rank==min(1056,(2*one)//t)
        # A profile that only reads these recordings could save this prefix.
        # All actual runs use the full bank to support variable durations.
        sliced=dict(center=arrays['center'],basis=arrays['basis'][:,:rank].copy(),rms=arrays['rms'][:rank])
        b=BytesIO()
        np.savez(b,**sliced)
        size=b.tell()
        b.seek(0)
        with np.load(b,allow_pickle=False) as z:
            assert all(np.array_equal(z[k],v) for k,v in sliced.items())
        assert sum(v.nbytes for v in sliced.values())==4*(d*(rank+1)+rank)
        assert size==shared-4*(d+1)*(1056-rank)
        stats[str(div)]=dict(**details,bytes=one,profiles=dict(
            full=dict(shared_bytes=shared,break_even=break_even(shared,one,8*d)),
            fixed_length=dict(shared_bytes=size,break_even=break_even(size,one,8*d))))
    return dict(baseline_bytes=8*d,seconds=10.25,profiles=stats,sha256=info['sha'])


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    models={m:entries(m) for m in MODELS}
    for model,v in models.items():
        for div,row in v['profiles'].items():
            print(model,div,row['bytes'],row['rank'],[p['break_even'] for p in row['profiles'].values()])
    save(A/'storage.json',dict(lock=locked(),models=models))
