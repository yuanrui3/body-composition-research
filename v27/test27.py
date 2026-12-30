"""Synthetic tests for region pooling, missingness and output rules."""
import unittest
import numpy as np
import model27 as m


class RegionalTest(unittest.TestCase):
    def test_paired_changes(self):
        from compare27 import paired_summary
        a=np.arange(20)
        result=paired_summary(a,a-2)
        self.assertEqual(result,dict(n=20,change=-2,low=-2,high=-2))
        with self.assertRaises(ValueError):
            paired_summary(a,np.full_like(a,np.nan,dtype=float))

    def setUp(self):
        self.h=dict(geom=np.zeros((5,6)),std=np.ones((5,6)),known=np.ones(5,bool),
                    scale=np.ones(5),center=np.zeros((5,m.D)),bounds=[5,50],
                    allowed=[True,True,False],width=[7,9,100],
                    beta=np.zeros(5*(m.D+m.G+1)),bias=20.)
        self.a=m.empty()
        self.a[:2,0]=.5
        self.b=m.empty()
        self.b[2:,0]=1
    def test_tiers(self):
        self.assertEqual(m.decide(self.h,[])['status'],'regions')
        self.assertEqual(m.decide(self.h,[self.b])['status'],'calibration')
        r=m.decide(self.h,[self.a])
        self.assertNotIn('pct',r)
        self.assertEqual([r['low'],r['high']],[11.,29.])
        r=m.decide(self.h,[self.a,self.b])
        self.assertEqual((r['pct'],r['regions'],r['used']),(20.,5,2))
        self.h['bias']=75.
        self.assertEqual(m.decide(self.h,[self.b,self.a])['status'],'range')

    def test_missingness(self):
        x=m.features(self.h,self.a)
        self.a[2:,1:]=100.
        np.testing.assert_array_equal(m.features(self.h,self.a),x)
        self.a[0,1]=4.1
        self.assertEqual(m.decide(self.h,[self.a])['status'],'regions')
        self.a[0,1]=np.nan
        with self.assertRaises(ValueError):m.decide(self.h,[self.a])

    def test_per_region(self):
        self.b[0,0]=1.
        self.a[0,-1]=10.
        batch=np.stack([self.a,self.b])
        x=m.evidence(self.h,batch)[0]
        self.assertAlmostEqual(x[0,-1],2.)
        np.testing.assert_allclose(x,m.evidence(self.h,batch[::-1])[0])
        many=np.repeat(self.a[None],5,axis=0)
        many[:,0,0]=[.2,.3,.4,.5,.6]
        many[:,1,0]=0.
        self.assertEqual(m.evidence(self.h,many)[2],4)
        many[:,0,0]=.5
        self.assertEqual(m.evidence(self.h,many)[2],5)

if __name__=='__main__':unittest.main()
