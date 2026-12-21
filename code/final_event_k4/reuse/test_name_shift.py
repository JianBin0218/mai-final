"""Exact tests for empirical question reweighting, independent of study answers."""
from fractions import Fraction as F
from itertools import product, permutations
import unittest

from name_shift import boundary


class Tests(unittest.TestCase):
    def test_closed_and_open(self):
        w=dict(a=2,b=1)
        self.assertIsNone(boundary(w,{'a':F(1),'b':F(0)},False))
        self.assertEqual(boundary(w,{'a':F(1),'b':F(0)},True),F(2,3))
        self.assertEqual(boundary(w,{'a':F(1),'b':F(-1)},False),F(1,6))
        self.assertEqual(boundary(w,{'a':F(1),'b':F(-2)},True),0)
        self.assertEqual(boundary(w,{'a':F(1),'b':F(-3)},False),0)
        self.assertIsNone(boundary({'x':1},{'x':F(1)},True))

    def test_small_simplex(self):
        # For slacks in {-1,0,1,2} all distinct differences divide six. With
        # six starting counts the first boundary point is on a grid of 1/36.
        # Enumerate the entire grid without sorting by gain.
        grid=[(i,j,36-i-j) for i in range(37) for j in range(37-i)]
        for start in set(permutations((1,2,3)))|{(2,2,2)}:
            ds=[F(sum(abs(x-6*y) for x,y in zip(w,start)),72) for w in grid]
            for g in product(range(-1,3),repeat=3):
                want=min((ds[i] for i,w in enumerate(grid) if sum(x*y for x,y in zip(w,g))<=0),default=None)
                w=dict(enumerate(start))
                v=dict(enumerate(map(F,g)))
                self.assertEqual(boundary(w,v,True),want)
                self.assertEqual(boundary(w,v,False),want if min(g)<0 else None)

    def test_transfer_across_multiple_donors(self):
        # Remove 1/4 at gain 5, then 1/6 at gain 2. Score falls 2 to 0.
        w=dict(a=1,b=1,c=2)
        scores=dict(a=F(-1),b=F(5),c=F(2))
        self.assertEqual(boundary(w,scores,True),F(5,12))


if __name__=='__main__':unittest.main()
