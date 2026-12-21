"""Preserve signed zero in the independent cache check for probe medians.

The original locked anchors.py validates the scores numerically. Its optional
raw-byte check used np.median, which can turn a tied second-layout -0 into
+0. Reproduce the actual computation by selecting the middle order statistic.
"""
import gzip
import json
import os
import sys
import numpy as np
from anchors import A,C,unpack,report,sha,save,digest


def offsets(scores):
    z=np.asarray(scores,dtype='<f4')
    assert z.shape==(2,19,2,2) and np.isfinite(z).all()
    # The writer first subtracts the two option logits, then negates layout B.
    margin=(z[...,0]-z[...,1])*np.array([1.,-1.],dtype='<f4')
    mid=np.sort(margin,axis=1)[:,9,:].copy()
    v=mid.view('<u4')
    return ((v+32767+((v>>16)&1))>>16).astype('<u2')


def self_test():
    a=np.zeros((2,19,2,2),dtype='<f4')
    assert offsets(a).tolist()==[[0,32768],[0,32768]]
    for x,v in [(1.+1/256,0x3f80),(1.+3/256,0x3f82),(-1.-1/256,0xbf80)]:
        a[...,0]=x
        assert offsets(a).tolist()==[[v,v^32768]]*2


def check(m,cache):
    cfg,rows=unpack(m,False)
    assert len(cfg['probes'])==19
    negative_zeros=[]
    width=4096 if m=='qwen' else 3584
    for i in range(20):
        path=A/m/'anchored'/f'{i:02d}.json.gz'
        body=json.loads(gzip.decompress(path.read_bytes()))
        if cache:
            p=C/'anchored'/m/f'{i:02d}.npy'
            assert sha(p)==body['file']
            raw=np.load(p,allow_pickle=False)
            assert raw.dtype==np.uint8 and raw.shape==(4,8*width)
        for j,row in enumerate(body['rows']):
            assert row==rows[4*i+j]
            bits=offsets(row['probes'])
            decoded=(bits.astype('<u4')<<16).view('<f4')
            # Compare signs too. The decimal archive retains the minus on a zero.
            assert decoded.tobytes()==np.asarray(row['offset'],dtype='<f4').tobytes()
            if cache:
                assert digest(raw[j].tobytes())==row['packet']
                assert raw[j,-8:].tobytes()==bits.tobytes()
            for choice,layout in zip(*np.where(bits==0x8000)):
                negative_zeros.append([4*i+j,int(choice),int(layout)])
    print(m,'validated',len(rows)*4,'offsets, negative zero positions',negative_zeros)
    return dict(source=sha(A/m/'anchored/complete.json'),count=4*len(rows),negative_zeros=negative_zeros)


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    self_test()
    if '--self-test' not in sys.argv:
        audit={m:check(m,'--cache' in sys.argv) for m in ('qwen','dasheng')}
        save(A/'anchor_offsets.json',audit)
        scores={m:report(m,False) for m in ('qwen','dasheng')}
        save(A/'anchor_results.json',dict(models=scores,expand=all(r['advance'] for r in scores.values())))
