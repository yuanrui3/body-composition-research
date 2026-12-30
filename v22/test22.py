"""Synthetic checks. No private study inputs are required."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import model22 as m
import study22 as study


class Correction(unittest.TestCase):
    def test_weights(self):
        np.testing.assert_equal(m.targets([19.99,20,15],[True,True,False]),[3,1,1])
        with self.assertRaises(ValueError):
            m.targets([np.nan],[True])
        with self.assertRaises(ValueError):
            m.targets([19],[1])

    def test_ridge(self):
        rng=np.random.default_rng(7)
        x=rng.normal(size=(23,2,4))
        p=rng.normal(20,3,23)
        y=p+rng.normal(size=23)
        weights=m.targets(y,np.arange(23)%2==0)
        w=m.fit(x,p,y,weights)
        a=m.design(w,x,p)
        primal=np.linalg.solve(a.T @ (weights[:,None]*a)+3*np.eye(a.shape[1]),a.T @ (weights*(y-p)))
        np.testing.assert_allclose(primal,w['coef'],atol=1e-11)
        for sign in (-1,1):
            w['coef'][:]=0
            w['coef'][0]=sign*100
            np.testing.assert_allclose(m.adjust(w,x,p),p+sign*2)
        with self.assertRaises(ValueError):
            m.adjust(w,x[:,:1],p)
        with self.assertRaises(ValueError):
            m.adjust(w,x,p[:-1])
        x[0,0,0]=np.nan
        with self.assertRaises(ValueError):
            m.adjust(w,x,p)

    def test_outer_fold_isolation(self):
        rng=np.random.default_rng(3)
        n=25
        folds=np.arange(n)%5
        held=folds==0
        bags=rng.normal(size=(n,2,6,1024))
        first=bags[:,0]
        styles=rng.normal(size=(n,6,6,1024))
        d=study.differences(first,styles)
        y=rng.normal(21,3,n)
        f=rng.random(n)<.5
        data=(np.zeros((n,1,2,1,1)),bags,y,f,None,first,styles)
        original=study.evaluate(data,d,folds)[:2]
        y[held]+=20
        f[held]=~f[held]
        d[held]*=8
        changed=study.evaluate(data,d,folds)[:2]
        self.assertTrue(np.isfinite(original[1][held]).all())
        for a,b in zip(original,changed):
            np.testing.assert_allclose(a[held],b[held],equal_nan=True,atol=1e-10)

    def setUp(self):
        self.v=dict(beta=np.zeros((6,1024)),bias=21.,bases=np.zeros((6,24,1024)),
                    bounds=[10,30],direction=np.zeros(1024),min_sim=-1.)
        self.w=dict(center=np.zeros((6,1024)),scale=np.ones(6),location=21.,spread=1.,
                    coef=np.r_[1.,np.zeros(6145)])
        self.x=np.random.default_rng(2).normal(size=(9,6,1024))

    def test_decisions(self):
        v,w,x=self.v,self.w,self.x
        result=m.decision(v,w,x)
        self.assertEqual((result['v21'],result['v22'],result['used']),(21.,22.,4))
        self.assertEqual(m.decision(v,w,x[:1])['status'],'need_views')
        self.assertEqual(m.decision(v,w,x[[1,1]])['status'],'duplicate')
        self.assertEqual(m.decision(v,w,x[:,:2])['status'],'regions')
        v['bounds']=[10,21.5]
        out=m.decision(v,w,x)
        self.assertEqual((out['status'],out['v21'],out['v22']),('adjusted_range',21.,None))
        v['bounds']=[21.5,30]
        self.assertIsNone(m.decision(v,w,x)['v22'])
        v['min_sim']=.7
        out=m.decision(v,w,x)
        self.assertEqual((out['status'],out['v21'],out['v22']),('appearance',None,None))

    def test_model_pairing(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(m.base,'load',return_value=self.v):
            path=Path(directory)/'test.npz'
            m.save(self.w,self.v,path)
            v,w=m.load(path)
            self.assertEqual(m.decision(v,w,self.x)['v22'],22.)
            self.v['bias']+=.1
            with self.assertRaises(ValueError):
                m.load(path)


if __name__=='__main__':
    unittest.main()
