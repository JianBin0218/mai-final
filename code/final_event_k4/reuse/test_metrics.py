"""CPU-only checks against known labels and constructed counterexamples."""
import numpy as np
import unittest
from analyze import report,Draws
from metrics import BITS,independent,scores,summarize,spotcheck
from measures import pred


def explicit(bits):
    return (np.asarray(bits,dtype=float)[...,None,None]*2-1)*np.array([[1.,-1.],[-1.,1.]])


def synthetic(bits):
    n=len(bits)
    enc=[]
    dec=[]
    for truth in bits:
        z=explicit(truth)
        early=np.tile(z[None,:,None],(6,1,n,1,1))
        repeat=np.tile(z[None],(6,1,1,1))
        enc.append(dict(full=z,original=early[:3],matched=early,
                        balanced=early,blind=repeat[:,None]))
        dec.append(dict(cross=early,q4_direct=z,pool4=z,legacy=z,q8_direct=z,bf_direct=z,
                        q8_rebind=repeat,bf_rebind=repeat,
                        header=np.broadcast_to(truth.astype(int)*2-1,(3,n)),single=z[0],
                        single_direct=z[0],same_batch=repeat))
    return enc,dec


class Checks(unittest.TestCase):
    def test_orientation(self):
        z=independent(explicit(BITS)[None])
        self.assertTrue(np.array_equal(pred(z)[0,:,0,:,1],BITS))
        for truth,sign in [(BITS,1),(~BITS,-1)]:
            p=np.repeat(explicit(truth)[None,:,:,None],4,axis=3)
            v=summarize(p,z)
            self.assertEqual(v['S'][0],sign)
            self.assertEqual(v['redirect'][0],.5)
            self.assertEqual(v['redirect_pair'][0],0.)
            self.assertEqual(v['both_correct'][0],0.)
        v=summarize(z,z)
        self.assertEqual(v['S'][0],0.)
        self.assertEqual(v['redirect_pair'][0],1.)

    def test_fixed_letters(self):
        for bits in (BITS,np.eye(3)):
            z=independent(explicit(bits)[None])
            for v in (np.zeros_like(z),np.ones(z.shape[:-2]+(1,1))*explicit(True)):
                s=summarize(v,z)
                self.assertEqual(s['redirect'][0],.5)
                self.assertEqual(s['redirect_pair'][0],0.)
                self.assertEqual(s['both_correct'][0],0.)
                if not v.any():self.assertEqual(s['tied'][0],1.)

    def test_pipeline(self):
        for bits in (BITS,np.eye(3)):
            enc,dec=synthetic(bits)
            row=scores(enc,dec)
            for info in spotcheck(dec[0]).values():
                self.assertEqual(info['mismatch'],0)
            for k in ('rebind','direct','rewrite','split','blind','full'):
                for m in ('match','match_pair','redirect','redirect_pair','both_correct','agree_rewrite'):
                    self.assertTrue(np.allclose(row[k][m],1.),(k,m,row[k][m]))
            self.assertTrue(np.allclose(row['matched']['redirect_pair'],0.))
            for policy in ('rebind','direct'):
                draw=Draws(2,dict(groups=123,seeds=124,n=1024))
                table,data=report([row,row],policy,draw)
                for k in ('policy','direct','rebind'):
                    for d in ('groups','crossed'):
                        self.assertTrue(table['tests'][k][d]['passed'])
                self.assertEqual(table['contrasts']['rebind-matched']['match_pair']['groups'],[0.,0.])
                self.assertAlmostEqual(table['contrasts']['rebind-q4_early']['redirect_pair']['groups'][0],100.)
                self.assertEqual(data['direct']['match_pair'].shape,(2,1))

    def test_shared_resampling(self):
        d=Draws(2,dict(groups=1,seeds=2,n=1000))
        a=np.array([[1.,0.,1.],[0.,0.,1.]])
        e=d.estimate(a)
        self.assertEqual(e['mean'],50.)
        self.assertTrue(np.allclose(e['groups'],[100./3,200./3]))
        self.assertEqual(e['crossed'],[0.,100.])
        self.assertEqual(d.estimate(a-a)['crossed'],[0.,0.])

if __name__=='__main__':unittest.main()
