"""No participant data required."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v28'))
import model28 as v
import model29 as n
import numpy as np

class Checks(unittest.TestCase):
    def setUp(self):
        h=dict(known=np.ones(5,bool),std=np.ones((5,6)),geom=np.zeros((5,6)),
               allowed=np.array([True,True,False]),center=np.zeros((5,1024)),scale=np.ones(5),
               beta=np.zeros(5*(v.m.G+v.m.D+1)),bias=20.,bounds=[10,40],width=[7,8,8])
        self.h=h
        self.s=n.Sampler(h,np.zeros(3))

    def frame(self,i):
        x=np.zeros(v.m.SHAPE)
        x[[0,2],0]=.8
        x[[0,2],7+i]=1
        return x

    def test_pause_resume_and_fresh_clip(self):
        for i in range(8):
            out=self.s.push(self.frame(i))
            self.assertEqual(out['sampling'],'stable' if i==7 else 'continue')
        resumed=self.s.push(self.frame(8))
        self.assertEqual((resumed['sampling'],resumed['clipChecks'],resumed['used']),('continue',1,9))
        other=self.s.push(self.frame(9),1)
        self.assertEqual((other['clipChecks'],other['clips'],other['used']),(1,2,10))

    def test_changed_region_and_upper_only(self):
        for i in range(7):
            x=self.frame(i)
            x[2]=0
            self.assertNotIn('pct',self.s.push(x))
        self.assertEqual(self.s.push(self.frame(7))['sampling'],'continue')
        self.assertEqual(self.s.push(self.frame(8),video=False)['sampling'],'continue')

    def test_diversity(self):
        prior=[self.frame(i) for i in range(4)]
        near=prior[0].copy()
        near[[0,2],11]=.2
        self.assertFalse(n.informative(self.h,near,prior))
        for change in ('quality','shape','area'):
            x=near.copy()
            if change=='quality':x[0,0]=.95
            if change=='shape':x[0,1:7]=1.
            if change=='area':x[3]=x[0]
            self.assertTrue(n.informative(self.h,x,prior))

    def test_duplicates_never_signify_stability(self):
        for i in range(8):out=self.s.push(self.frame(0))
        self.assertEqual(out['used'],1)
        self.assertEqual(out['sampling'],'continue')
        for i in range(5):out=self.s.push(None)
        self.assertEqual(out['sampling'],'idle')
        self.assertEqual(out['pct'],20.)

    def test_conflicting_halves(self):
        self.h['beta'][:4]=10
        for i in range(8):out=self.s.push(self.frame(i))
        self.assertEqual(out['halfCheck'],'unstable')
        self.assertEqual(out['sampling'],'continue')

    def test_limit(self):
        for i in range(64):
            out=self.s.push(self.frame(i),video=False)
        self.assertEqual((out['used'],out['sampling']),(64,'limit'))
        with self.assertRaises(ValueError):self.s.push(self.frame(64))

if __name__=='__main__':unittest.main()
