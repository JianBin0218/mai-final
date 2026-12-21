"""Check the public file format, reduction and original experimental rate code on CPU."""
import json,tempfile,subprocess,os,unittest
from pathlib import Path
import numpy as np
from capacity import size,reduce_record,check
from worker import A
from rates import shrink


def data(m,t,div=1):
    n=size(m)*8//div
    rank=min(1056,2*n//t)
    rng=np.random.default_rng(t)
    v=rng.integers(0,15,(t,min(1056,16*size(m)//t)),dtype=np.uint8)
    stream=np.zeros(n*2,dtype=np.uint8)
    stream[:rank*t]=v[:,:rank].ravel()
    out=stream[::2]+16*stream[1::2]
    out[-2:]=[t%256,t//256]
    return out.tobytes()


class TestReduction(unittest.TestCase):
    def test_repeated(self):
        for m,frames in [('qwen',[1,26,32,61,124,217,255,256,257,749,750]),
                         ('dasheng',[1,2,5,9,26,30,47,49,50,51,52,150,160])]:
            for t in frames:
                raw=data(m,t)
                z=raw
                for j in (1,2,4,8):
                    self.assertEqual(reduce_record(m,raw,j),data(m,t,j))
                    z=reduce_record(m,z,j)
                    self.assertEqual(z,data(m,t,j))
                    h=check(m,z)
                    self.assertEqual((h['frames'],h['divisor']),(t,j))
                    if j>1 and t==(256 if m=='qwen' else 51):
                        self.assertEqual(shrink(np.frombuffer(raw,dtype=np.uint8),size(m),j).tobytes(),z)
                with self.assertRaises(ValueError):reduce_record(m,z,2)

    def test_rejection(self):
        for m,t in [('qwen',256),('dasheng',51)]:
            z=data(m,t)
            check(m,z)
            for malformed in (z[:-1],z+b'xx',b'\xff'+z[1:],z[:-2]+b'\x00\x00',z[:-2]+b'\xff\xff'):
                with self.assertRaises(ValueError):check(m,malformed)
            other='dasheng' if m=='qwen' else 'qwen'
            with self.assertRaises(ValueError):check(other,z)

    def test_cli(self):
        folder=A/'build'
        folder.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            src=Path(tmp)/'original.bin'
            dest=Path(tmp)/'small.bin'
            src.write_bytes(data('qwen',256))
            r=subprocess.check_output([os.sys.executable,str(A/'archive_cli.py'),'reduce',
                'qwen',str(src),str(dest),'--divisor','4'])
            assert json.loads(r)['divisor']==4 and dest.read_bytes()==data('qwen',256,4)
            assert src.read_bytes()==data('qwen',256)


    def test_factor_cli(self):
        from capacity import position_rule
        from factor import unpack
        folder=A/'build'
        folder.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            for model,t in [('qwen',256),('dasheng',51)]:
                src=Path(tmp)/(model+'.bin')
                full=data(model,t)
                src.write_bytes(full)
                assert position_rule(model,'4',check(model,full))=='optimal_time_4'
                for div in [8,4,2]:
                    dest=Path(tmp)/(model+str(div)+'.bin')
                    command=[os.sys.executable,str(A/'archive_cli.py'),'reduce',model,str(src),str(dest),'--codec','factor']
                    if div!=8:command.extend(['--divisor',str(div)])
                    result=json.loads(subprocess.check_output(command))
                    assert result['codec']=='factor' and result['divisor']==div and src.read_bytes()==full
                    raw=dest.read_bytes()
                    r=check(model,raw)
                    assert r['frames']==t and r['codec']=='factor'
                    assert result['bytes']==len(raw)==len(full)//div
                    with self.assertRaises(ValueError):position_rule(model,'4',r)
                    with self.assertRaises(ValueError):reduce_record(model,raw,div)
                    with np.load(A/model/'frame_pca.npz',allow_pickle=False) as z:rms=z['rms']
                    y=unpack(raw,rms,size(model))
                    assert y.shape==(t,r['axes']) and np.isfinite(y).all()


if __name__=='__main__':unittest.main()
