"""Check progressive CLI, including an isolated session with only a physical prefix."""
import tempfile
import sys
from pathlib import Path
import numpy as np
from worker import A,C
from design import MODELS,sha,save,read
from demo_check import invoke
import progressive as pc
import adaptive as ad


def example(m,live):
    width=4096 if m=='qwen' else 3584
    if live:
        from plane_pilot import inputs,cases
        key,g=next(iter(cases()))
        meta=read(inputs(m))['records'][key][0]
        assert meta['source']==g[0]['wave']
        with np.load(C/'adaptive_dev'/m/(key+'.npz'),allow_pickle=False) as f:
            full=f['adaptive'][0].tobytes()
        selected=g[0]
    else:
        x=np.random.default_rng(7341).normal(size=(28,width)).astype(np.float32)
        space=(np.eye(width,1280,dtype=np.float32),np.zeros(width,np.float32)) if m=='qwen' else None
        full=ad.encode(x,space)
    tmp=A/'build'
    tmp.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp,prefix='check-prefix-') as base:
        root=Path(base)
        src=root/'adaptive.bin'
        rearranged=root/'archive.bin'
        inverse=root/'recovered.bin'
        src.write_bytes(full)
        info=invoke('arrange',m,src,rearranged)
        assert info['codec']=='progressive' and info['divisor']==1 and info['mode']=='planes'
        raw=rearranged.read_bytes()
        assert raw==pc.permute(full,width)
        reverse=invoke('invert',m,rearranged,inverse)
        assert src.read_bytes()==inverse.read_bytes() and reverse['sha256']==sha(src)
        if live:assert sha(src)==meta['raw'] and sha(rearranged)==meta['files']['adaptive']['sha']
        src.unlink()
        inverse.unlink()
        out=rearranged
        for div in ([2] if live else (2,4,8)):
            old=out
            out=root/f'prefix-{div}.bin'
            check=invoke('prefix',m,old,out,'--divisor',div)
            assert out.read_bytes()==raw[:8*width//div]
            assert check==invoke('inspect',m,out)
            assert check['bytes']==8*width//div and check['sha256']==sha(out)
            old.unlink()
        assert list(root.iterdir())==[out]
        if live:
            assert sha(out)==meta['files']['planes2']['sha']
            reply=invoke('ask',m,out,*selected['stems'])
            assert reply['method']==read(A/'lock.json')['choices'][m]['method']
            assert reply['codec']=='progressive' and reply['sha256']==sha(out) and reply['bytes']==4*width
            assert [v['question'] for v in reply['answers']]==selected['stems']
            assert all(v['answer'] in ('yes','no') for v in reply['answers'])
            for record in (info,check,reply,reverse):
                del record['record']
            save(A/m/'prefix_example.json',dict(source=meta['source'],full=info,inverse=reverse,prefix=check,
                      reply=reply,truth=selected['bits'],study='old name-transfer screen'))
    print(m,'isolated model read' if live else 'CPU round trip and nested cuts','passed')


if __name__=='__main__':
    for m in MODELS:example(m,'--live' in sys.argv)
