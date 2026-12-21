"""Small independent checks for optimization, angles and exact payload cost."""
import itertools
import unittest
import numpy as np
import adaptive as ad


class Acoustic(unittest.TestCase):
    def test_orthonormal(self):
        rng = np.random.default_rng(25)
        for n in (1,3,51,64,257,1280,3584):
            x = rng.normal(size=(5,n)).astype(np.float32)
            y = ad.mix(x,'time')
            np.testing.assert_allclose(x, ad.unmix(y,'time'), rtol=0, atol=2.e-6)
            np.testing.assert_allclose(x@x.T, y@y.T, rtol=1.e-5, atol=.003)
            for b in (1,2,4,7,11):
                q = ad.discretize(ad.norm(x), b)
                self.assertTrue((q<2**b).all())
                np.testing.assert_allclose(np.linalg.norm(ad.directions(q,b),axis=1),1.,atol=2.e-6)

    def test_optimum(self):
        rng = np.random.default_rng(5)
        for t,k,shift in ((7,11,1),(6,16,3),(13,25,0)):
            for size in [24,38,54,92]:
                values = rng.random((5,4))
                bits = ad.allocate(values,t,k,size,shift)
                def score(w):
                    return sum(values[i,a-1] for i,a in enumerate(w))
                def cost(w):
                    return 48+len(w)*(24+t*shift)+(k+t)*sum(w)
                expected = max(score(w) for r in range(1,6)
                               for w in itertools.product(range(1,5),repeat=r) if cost(w)<=8*size)
                self.assertAlmostEqual(score(bits),expected)
                self.assertLessEqual(cost(bits),8*size)

    def test_packets(self):
        rng = np.random.default_rng(412)
        for d,t,k in ((3584,1,3584),(3584,51,3584),(4096,13,1280),(4096,256,1280)):
            space = None if d==3584 else (np.eye(d,k,dtype=np.float32),np.zeros(d,np.float32))
            x = rng.normal(size=(t,4)) @ rng.normal(size=(4,d))
            x[:,k:] = 0.
            x = x.astype(np.float32)
            for fixed in (True,False):
                for divisor in (1,8):
                    raw = ad.encode(x,space,fixed,divisor)
                    y = ad.decode(raw,space)
                    meta = ad.layout(raw,d)[0]
                    self.assertEqual(y.shape,x.shape)
                    self.assertEqual(len(raw),8*d//divisor)
                    used = 48+24*meta['rank']+sum(meta['left'])*t+sum(meta['right'])*k
                    self.assertEqual(used+meta['unused_bits'],8*len(raw))
                    self.assertLess(np.linalg.norm(y-x), np.linalg.norm(x))
                    if divisor==1 and not fixed:
                        self.assertLess(np.linalg.norm(y-x),.05*np.linalg.norm(x))
                    for bad in (raw[:-1], b'\0'+raw[1:],raw[:2]+b'\0\0'+raw[4:],
                                raw[:6]+b'\0'+raw[7:],raw[:4]+b'\xff\xff'+raw[6:]):
                        with self.assertRaises(ValueError):ad.decode(bad,space)
                    if meta['unused_bits']>0:
                        with self.assertRaises(ValueError):ad.decode(raw[:-1]+b'\xff',space)
        z = np.zeros((51,3584),np.float32)
        self.assertTrue(np.array_equal(ad.decode(ad.encode(z,None),None),z))
        z[1,0] = np.nan
        with self.assertRaises(ValueError):ad.encode(z,None)

    def test_manual_bitstream(self):
        # Three frames, one atom. Check packed order without calling the reader.
        x = np.random.default_rng(52).normal(size=(3,3584)).astype(np.float32)
        raw = ad.encode(x,None,True)
        self.assertEqual(raw[:6],b'\xf5\xff\x03\x00\x03\x00')
        self.assertEqual(raw[6:9],b'\x33'*3)
        dat = int.from_bytes(raw[15:],'little')
        r = np.array([(dat>>(3*i))&7 for i in range(3*(3+3584))])
        l,u,_ = ad.components(x,3)
        np.testing.assert_array_equal(ad.discretize(l,3).ravel(),r[:9])
        np.testing.assert_array_equal(ad.discretize(u,3).ravel(),r[9:])


if __name__=='__main__':
    unittest.main()
