"""Positive and negative controls with known answers. No inference required."""
import hashlib
import unittest
import numpy as np
from analyze import records, measure
from design import prompts, wanted, SEEDS


def fixture(mode, g=0, first=0, second=0):
    c = dict(path=f"group-{g}-{first}-{second}", group=g, domain="ESC",fold=0,
             bits=[1-first,first,1-second,second],stems=[f"Can you hear {s}?" for s in "abcd"])
    writers, readers=prompts(c)
    def scores(w, arm):
        values={}
        for k in readers:
            if arm!="full" and not wanted(k,w):
                continue
            form,t,order=k.split("/")
            t,order=int(t),int(order)
            truth=c["bits"][t] ^ int(form=="absent")
            if arm=="full" or form=="identity" or mode=="factual":
                ans=truth
            elif mode=="letter":
                ans=1-order
            elif mode=="one" and t%2:
                ans=truth
            else:
                ans=c["bits"][w] ^ int(arm=="edit" or (mode=="both" and arm=="sham"))
            values[k]=[1.,0.] if ans!=order else [0.,1.]
        return values
    item=dict(path=c["path"], full=scores(0,"full"), states=[])
    for seed in SEEDS:
        for w in range(4):
            sign=2*c["bits"][w]-1
            arms=("original","edit","sham")
            item["states"].append(dict(seed=seed,w=w,shift=-2*sign,control=2*sign,
                coord={k:(-sign if k=="absent" else sign) for k in writers},
                hashes={a:hashlib.sha256(f"{a}-{w}".encode()).hexdigest() for a in arms},
                ridge={str(t):{a:2*c["bits"][t]-1 for a in (*arms,"center")} for t in range(4) if t//2!=w//2},
                logits={a:scores(w,a) for a in arms}))
    return c,item


class Controls(unittest.TestCase):
    def test_joint(self):
        for mode,effect in (("coupled",1),("both",0),("one",0),("factual",0),("letter",0)):
            for row, v in records(*fixture(mode)):
                self.assertEqual(v["diff_joint"],effect)
                self.assertEqual(v["diff_strict"],effect)
                self.assertEqual(v["diff_cross"],effect)
                self.assertEqual(v["full_both"],1)
                self.assertEqual(v["absent_axis_truth"],1)
                self.assertEqual(v["absent_axis_presence"],0)
                self.assertEqual(v["ridge_center"],1)

    def test_quartets(self):
        cases=[]
        for g in range(32):
            for i in range(2):
                for j in range(2):
                    cases.extend(records(*fixture("coupled" if g%2 else "factual",g,i,j)))
        result=measure(cases,"ESC")
        # Every odd quartet has a perfect effect and every even one zero.
        draws = np.random.default_rng(20261212).multinomial(32,[1/32]*32,10000)
        lo,hi=np.quantile(draws[:,1::2].sum(axis=1)/32,[.025,.975])
        self.assertEqual(result["estimates"]["diff_joint"],[.5,lo,hi])
        self.assertLess(lo,.4)
        self.assertGreater(hi,.6)
        self.assertEqual(result["estimates"]["ridge_flip_diff"][0],.5)
        self.assertEqual(result["estimates"]["original_both"][0],.5)
        self.assertEqual(result["states"],1536)
        self.assertEqual(result["eligible"],3072)

    def test_corrupt_donor(self):
        c,item=fixture("coupled")
        item["states"][1]["coord"]["canonical"]=22
        with self.assertRaises(AssertionError):
            list(records(c,item))


if __name__=="__main__":
    unittest.main()
