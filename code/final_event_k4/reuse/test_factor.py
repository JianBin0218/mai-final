"""CPU checks of lengths, orientation, bit packing and the packet-only reconstruction."""
import numpy as np
import unittest
from factor import convert,inspect,unpack,make_factor,dimensions,rotation,threebits,levels,SMALL
from factor import frame_coefficients,round_vectors,directions
from worker import A
from design import read
from integrity import record


class TestFactor(unittest.TestCase):
    def test_bits(self):
        rng=np.random.default_rng(321)
        for n in [1,7,8,9,53,400]:
            q=rng.integers(0,8,size=n,dtype=np.uint8)
            b=threebits(q)
            stream=int.from_bytes(b,'little')
            self.assertEqual(len(b),(3*n+7)//8)
            self.assertTrue(np.array_equal(q,[(stream>>(3*j))&7 for j in range(n)]))
            self.assertTrue(np.array_equal(levels(b,n),q))
            with self.assertRaises(ValueError):levels(b+b'\1',n)

    def test_files(self):
        rng=np.random.default_rng(321)
        desired=['pool_8','factor_2','factor_4','factor_8']
        for m,t in [('qwen',256),('qwen',401),('dasheng',51),('dasheng',121)]:
            d=read(A/m/'frame_pca.json')['width']
            rms=np.load(A/m/'frame_pca.npz',allow_pickle=False)['rms']
            k=min(1056,16*d//t)
            q=np.zeros(16*d,dtype=np.uint8)
            q[:t*k]=rng.integers(0,15,size=t*k)
            raw=(q[::2]+16*q[1::2]).tobytes()[:-2]+t.to_bytes(2,'little')
            z=frame_coefficients(raw,rms,d)
            files=convert(raw,rms,d,desired)
            self.assertEqual(set(files),set(desired))
            for key,v in files.items():
                p=inspect(v,d)
                div=int(key.split('_')[1])
                self.assertEqual((len(v),p['frames']),(8*d//div,t))
                with self.assertRaises(AssertionError):record(np.frombuffer(v,dtype=np.uint8),d,div=div)
                with self.assertRaises(ValueError):inspect(v[:-1],d)
                with self.assertRaises(ValueError):inspect(v[:2]+bytes(2)+v[4:],d)
                if p['unused']:
                    with self.assertRaises(ValueError):inspect(v[:-1]+b'\1',d)
                restored=unpack(v,rms,d)
                if key=='pool_8':
                    self.assertTrue(np.allclose(restored[0],restored[1]))
                    continue
                self.assertEqual(restored.shape,z.shape)
                self.assertTrue(np.linalg.norm(restored-z)<np.linalg.norm(z))
                with self.assertRaises(ValueError):inspect(v[:4]+b'\x00\x7c'+v[6:],d)
                separate=convert(raw,rms,d,[key])[key]
                self.assertEqual(v,separate)
            for side,n in [('time',t),('axis',k)]:
                r=rotation(n,side)
                self.assertTrue(np.allclose(r@r.T,np.eye(n),atol=1.e-11))

    def test_least_squares(self):
        z=np.random.default_rng(5).normal(size=(256,256))
        rms=np.linspace(.5,2.,256)
        enc=make_factor(z,rms,4096,[8])['factor_8']
        r=inspect(enc,4096)['rank']
        self.assertEqual(r,21)
        v=unpack(enc,rms,4096)/np.sqrt(rms)
        X=z/np.sqrt(rms)
        u,s,b=np.linalg.svd(X,full_matrices=False)
        l=rotation(256,'time')
        h=rotation(256,'axis')
        left=l.T@directions(round_vectors(l@u[:,:r]))
        right=h.T@directions(round_vectors(h@b[:r].T))
        original=(left*s[:r])@right.T
        design=np.stack([np.outer(a,b).ravel() for a,b in zip(left.T,right.T)],1)
        optimal=design@np.linalg.lstsq(design,X.ravel(),rcond=None)[0]
        self.assertLess(np.linalg.norm(X-v),np.linalg.norm(X-original))
        self.assertLess(np.linalg.norm(v.ravel()-optimal),.001*np.linalg.norm(optimal))


if __name__=='__main__':unittest.main()
