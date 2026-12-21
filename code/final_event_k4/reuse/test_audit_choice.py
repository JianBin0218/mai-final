"""Exact checks against every completion and subset on small generated tables."""
import itertools
import random
import unittest
from audit_choice import ask,inspect_table,interactive,verdict


def draw(rng,n,pairs):
    def counts():
        first=rng.randrange(pairs+1)
        return [first,rng.randrange(pairs+1-first)]
    return dict(pairs_per_slot=pairs,candidates=[dict(name='new',cost=1)],
                slots=[[counts(),counts()] for _ in range(n)])


def score(rows,truth):
    return sum(r[0][h] for r,h in zip(rows,truth))


def feasible(rows,replies,errors):
    for t in itertools.product(range(2),repeat=len(rows)):
        if sum(t[i]!=v for i,v in replies.items())<=errors:yield score(rows,t)


def guided(rows,n,truth,errors,mode):
    seen={}
    while True:
        out=ask(rows,n,seen,errors,mode)
        i=out['next_slot']
        if i is None:return out
        assert i not in seen
        seen[i]=truth[i]


class Checks(unittest.TestCase):
    def test_all(self):
        rng=random.Random(29383)
        for _ in range(70):
            x=draw(rng,6,10)
            rows,n=inspect_table(x,'new')
            truth=[rng.randrange(2) for i in rows]
            subset={i:v for i,v in enumerate(truth) if rng.randrange(2)}
            for e in (0,1,2):
                out=ask(rows,n,subset,e)
                vals=list(feasible(rows,subset,e))
                self.assertEqual((out['low'],out['high']),(min(vals),max(vals)))
                for policy in ('guided','width'):
                    final=guided(rows,n,truth,e,policy)
                    allvals=list(feasible(rows,dict(enumerate(truth)),e))
                    expected=verdict(min(allvals),max(allvals),n)
                    self.assertEqual(final['decision'],expected)
                flipped=draw(rng,0,10)
                other={}
                for i,r in enumerate(x['slots']):
                    f=rng.randrange(2)
                    flipped['slots'].append([q[::-1] if f else q[:] for q in r])
                    if i in subset:other[i]=subset[i]^f
                self.assertEqual(ask(*inspect_table(flipped,'new'),other,e),out)

    def test_optimal_if_hints_correct(self):
        rng=random.Random(7514)
        for _ in range(32):
            x=draw(rng,6,10)
            for s in x['slots']:
                if s[0][0]==s[0][1]:s[0]=[6,4]
            rows,n=inspect_table(x,'new')
            truth=[int(r[0][1]>r[0][0]) for r in x['slots']]
            for e in (0,1,2):
                best=None
                for count in range(len(rows)+1):
                    for ix in itertools.combinations(range(len(rows)),count):
                        vals=list(feasible(rows,{j:truth[j] for j in ix},e))
                        if verdict(min(vals),max(vals),n)!='unresolved':
                            best=count
                            break
                    if best is not None:break
                out=guided(rows,n,truth,e,'guided')
                self.assertEqual(None if out['decision']=='unresolved' else out['observed'],best)

    def test_boundaries(self):
        x=dict(candidates=[dict(name='new',cost=1)],pairs_per_slot=20,slots=[[[8,4],[7,2]]])
        self.assertEqual(interactive(x,'new',[])['next_slot'],0)
        self.assertEqual(interactive(x,'new',[[0,0]])['decision'],'pass')
        self.assertEqual(interactive(x,'new',[[0,1]])['decision'],'fail')
        y=interactive(x,'new',[[0,0]],errors=1)
        self.assertIsNone(y['next_slot'])
        self.assertEqual(y['decision'],'unresolved')
        for replies in ([[0,0],[0,1]],[[1,0]],[0],[[0,False]],[[0,2]],None):
            with self.assertRaises(ValueError):interactive(x,'new',replies)
        with self.assertRaises(ValueError):interactive(x,'new',[],errors=-1)
        with self.assertRaises(ValueError):interactive(x,'absent',[])
        with self.assertRaises(ValueError):interactive(x,'new',[],policy='oracle')


if __name__=='__main__':unittest.main()
