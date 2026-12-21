"""Standalone reordering, exact-boundary, abstention and sharpness checks."""
import itertools,json,random,unittest
from choose_record import choose


class Tests(unittest.TestCase):
    def test_boundary(self):
        x=dict(candidates=[dict(name=s,cost=c) for s,c in [('a',4),('b',2),('c',2),('d',1)]],
               slots=[[[15,3],[15,3],[14,2],[15,3],[13,3]]],pairs_per_slot=20)
        y=choose(x)
        self.assertEqual(y['selected'],'b')
        self.assertEqual(y['methods']['b']['high_pp'],5.)
        self.assertFalse(y['methods']['d']['eligible'])
        x['slots']=[[[15,3],[0,1],[2,1],[12,3],[13,0]]]
        self.assertIsNone(choose(x)['selected'])
        for invalid in ([21,0],[14,8],[-1,2],['2',1],[True,1],[3]):
            x['slots'][0][-1]=invalid
            with self.assertRaises(ValueError):choose(x)
        with self.assertRaises(ValueError):choose(dict(**x,truth='not an input'))

    def test_exact(self):
        rng=random.Random(338)
        for _ in range(80):
            def counts():
                a=rng.randrange(9)
                return [a,rng.randrange(9-a)]
            rows=[[counts(),counts()] for j in range(7)]
            x=dict(candidates=[dict(name='candidate',cost=4)],slots=rows,pairs_per_slot=8)
            info=choose(x)
            z=info['methods']['candidate']
            loss=[sum(v[0][j]-v[1][j] for v,j in zip(rows,layout)) for layout in itertools.product(range(2),repeat=7)]
            self.assertEqual((z['best'],z['worst']),(min(loss),max(loss)))
            rng.shuffle(rows)
            for cell in rows:
                if rng.randrange(2):
                    for v in cell:v.reverse()
            self.assertEqual(choose(x),info)


if __name__=='__main__':unittest.main()
