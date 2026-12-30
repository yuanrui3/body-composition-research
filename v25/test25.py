"""Synthetic checks of equal-person weighting, fit isolation and consistency reporting."""
import unittest
import numpy as np
import model25 as m
import predict25 as api
import study25 as study


class Consistency(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(25)
        self.rows=[self.rng.normal(size=(2+i%3,2,3)) for i in range(16)]
        self.head=dict(beta=self.rng.normal(size=(2,3)),bias=18.)
        self.cor=dict(center=np.zeros((2,3)),scale=np.ones(2),location=18.,spread=1.,coef=np.zeros(8))
        self.parent=(None,self.head,self.cor)
        self.aug=self.rng.normal(size=(16,5,2,3))

    def test_direct_fit(self):
        w=m.fit(self.parent,self.rows,self.aug)
        center=np.stack([x.mean(0) for x in self.rows])
        scale=np.sqrt(((center-center.mean(0))**2).sum(2).mean(0)*2)
        dev=(center-center.mean(0)).reshape(len(center),-1)
        diff=sum(1.5*(z-z.mean(0)).T @ (z-z.mean(0))/len(z) for z in [b.reshape(len(b),-1) for b in self.rows])
        for a,b in zip(self.aug,self.rows):
            z=(a-b[0]).reshape(len(a),-1)
            diff+=.1*z.T @ z/len(z)
        gram=3*dev.T @ dev+diff+len(center)*.002*np.diag(np.repeat(scale**2,3))
        np.testing.assert_allclose(w['beta'].ravel(),np.linalg.solve(gram,-diff @ self.head['beta'].ravel()),atol=1e-8)
        self.assertAlmostEqual(m.prev.M.raw(w,center.mean(0)),0.)

    def test_no_repeat_weight(self):
        w=m.fit(self.parent,self.rows)
        self.rows[0]=np.tile(self.rows[0],(2,1,1))
        other=m.fit(self.parent,self.rows)
        np.testing.assert_allclose(w['beta'],other['beta'],atol=1e-8)
        with self.assertRaises(ValueError):
            m.fit(self.parent,self.rows,self.aug[:,:4])

    def test_holdout(self):
        n=25
        folds=np.arange(n)%5
        rows=self.rng.normal(size=(n,2,6,32))
        styles=self.rng.normal(size=(n,6,6,32))
        y=self.rng.normal(22,4,n)
        f=np.arange(n)%2==1
        data=(np.zeros((n,1,2,1,1)),rows,y,f,None,rows[:,0],styles)
        d=study.old.differences(rows[:,0],styles)
        first=study.evaluate(data,d,folds)
        held=folds==2
        y[held]+=12
        f[held]=~f[held]
        d[held]*=2
        second=study.evaluate(data,d,folds)
        for a,b in zip(first,second):
            np.testing.assert_allclose(a[held],b[held],atol=1e-8)

    def test_pair_check(self):
        x=self.rng.normal(size=(4,6,1024))
        w=dict(beta=np.zeros((6,1024)),bias=20.,direction=np.zeros(1024),min_sim=-1.,
               bounds=[10.,30.],bases=np.zeros((6,24,1024)))
        c=dict(center=np.zeros((6,1024)),scale=np.ones(6),coef=np.zeros(6146),location=20,spread=1.)
        parent=(w,w,c)
        corr=dict(beta=np.zeros((6,1024)),bias=0.)
        self.assertEqual(api.compare(parent,corr,x)['max_pair_gap'],0.)
        self.assertEqual(api.compare(parent,corr,x[[0,0]])['status'],'duplicate')
        corr['beta'][0,0]=3.
        x[:,0,:]=0.
        x[:,0,0]=[1,1,-1,-1]
        out=api.compare(parent,corr,x)
        self.assertEqual(out['pair_check'],'inconsistent')
        self.assertAlmostEqual(out['max_pair_gap'],6.)
        w['min_sim']=.98
        self.assertIsNone(api.compare(parent,corr,x)['v25'])


if __name__=='__main__':
    unittest.main()
