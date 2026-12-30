"""Synthetic checks of the ranked variance penalty and input safeguards."""
import unittest
import numpy as np
import model24 as m
import study24 as study


class Test24(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(24)
        self.bags=[self.rng.normal(size=(2+i%3,3,4)) for i in range(32)]
        self.y=self.rng.normal(22,5,len(self.bags))
        self.x=np.stack([b.mean(0) for b in self.bags])

    def test_no_penalty_recovers_v21(self):
        a=m.M.fit(self.x,self.y)
        b=m.fit(self.bags,self.y,0)
        np.testing.assert_allclose(a['beta'],b['beta'],atol=1e-6)
        np.testing.assert_allclose(a['bias'],b['bias'],atol=1e-6)

    def test_direct_gradient(self):
        # Check the original full-dimensional objective without using the dual solve.
        w=m.fit(self.bags,self.y)
        center=self.x.mean(0)
        scale=np.sqrt(((self.x-center)**2).sum(2).mean(0)*3)
        x=((self.x-center)/scale[:,None]).reshape(len(self.y),-1)
        b=(w['beta']*scale[:,None]/self.y.std()).ravel()
        _,g=m.M.objective(b,x,(self.y-self.y.mean())/self.y.std(),m.M.pairs(self.y))
        for bag,z in zip(self.bags,self.x):
            d=((bag-z)/scale[:,None]).reshape(len(bag),-1)
            g+=.25*d.T @ (d @ b)/len(d)/len(self.y)
        np.testing.assert_allclose(g,0,atol=3e-5)

    def test_equal_person_weight(self):
        a=m.fit(self.bags,self.y)
        self.bags[0]=np.tile(self.bags[0],(2,1,1))
        b=m.fit(self.bags,self.y)
        np.testing.assert_allclose(a['beta'],b['beta'],atol=1e-6)
        with self.assertRaises(ValueError):
            m.fit(self.bags,self.y,-.01)

    def test_gates(self):
        w=dict(beta=np.zeros((6,1024)),bias=20.,direction=np.zeros(1024),min_sim=-1.,
               bounds=[10.,30.],bases=np.zeros((6,24,1024)))
        c=dict(center=np.zeros((6,1024)),scale=np.ones(6),coef=np.r_[-9.,np.zeros(6145)],location=20,spread=1.)
        x=self.rng.normal(size=(4,6,1024))
        model=(w,w,c)
        self.assertEqual(m.decision(model,x)['v24'],18.)
        self.assertEqual(m.decision(model,x[:1])['status'],'need_views')
        self.assertEqual(m.decision(model,x[[1,1]])['status'],'duplicate')
        self.assertEqual(m.decision(model,x[:,:2])['status'],'regions')
        w['bounds']=[19,30]
        self.assertEqual(m.decision(model,x)['status'],'range')
        w['min_sim']=.99
        self.assertEqual(m.decision(model,x)['status'],'appearance')

    def test_heldout_labels(self):
        n=25
        folds=np.arange(n)%5
        bags=self.rng.normal(size=(n,2,6,32))
        styles=self.rng.normal(size=(n,6,6,32))
        first=bags[:,0]
        y=self.y[:n].copy()
        f=np.arange(n)%2==0
        data=(np.zeros((n,1,2,1,1)),bags,y,f,None,first,styles)
        d=study.old.differences(first,styles)
        old=study.evaluate(data,d,folds)
        held=folds==1
        y[held]+=10
        f[held]=~f[held]
        d[held]*=3
        new=study.evaluate(data,d,folds)
        for a,b in zip(old,new):
            np.testing.assert_allclose(a[held],b[held],atol=1e-9)


if __name__=='__main__':
    unittest.main()
