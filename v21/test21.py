"""Offline synthetic checks. No study files required."""
from pathlib import Path
import unittest
import tempfile
import numpy as np
from augment import STYLES,transform
from data21 import differences
import model21 as m
import learn


class TestDomain(unittest.TestCase):
    def test_svd(self):
        a=np.random.default_rng(10).normal(size=(40,60))
        v,energy=learn.basis(a)
        _,s,vt=np.linalg.svd(a,full_matrices=False)
        q=vt[:24]
        np.testing.assert_allclose(v.T @ v,q.T @ q,atol=1e-6)
        self.assertAlmostEqual(energy,np.sum(s[:24]**2)/np.sum(s**2))
        with self.assertRaises(ValueError): learn.basis(np.ones((40,60)))

    def test_projection(self):
        x=np.array([[1.,1.,0],[0,0,1]])
        b=np.array([[1.,0.,0.]])
        z=m.project(x,b)
        np.testing.assert_allclose(z,m.normalize([[.1,1,0],[0.,0.,1.]]))
        self.assertTrue(np.isnan(m.project(np.full_like(x,np.nan),b)).all())
        with self.assertRaises(ValueError): m.project(x,b[:,:2])

    def test_heldout_never_enters_differences(self):
        x=np.random.default_rng(391).normal(size=(12,7,6,16))
        base=np.zeros((12,7,16))
        d=differences(base,x)
        x[:,:,-1]=np.nan
        np.testing.assert_array_equal(differences(base,x),d)
        self.assertEqual(d.shape,(12,7,5,16))
        self.assertEqual(STYLES[-1],'heldout')

    def test_pixels(self):
        x=np.zeros((1,3,224,224),np.float32)
        x[:,:,40:150,75:120]=1.5
        for name in STYLES:
            z=transform(x,name)
            self.assertEqual(z.shape,x.shape)
            self.assertTrue(np.isfinite(z).all())
            self.assertEqual(z.dtype,np.float32)
            self.assertTrue(z.flags.c_contiguous)
            self.assertTrue((z[:,:,:10]==0).all())

    def test_validation_and_save(self):
        rng=np.random.default_rng(21)
        x=m.normalize(rng.normal(size=(18,6,1024)))
        b=np.stack([np.eye(24,1024)]*6)
        s=np.repeat(x[:,:,None,:],5,axis=2)
        w=m.fit(m.transform(x,b),np.arange(18.),b,s,[0,18])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.npz'
            m.save(path,w)
            w=m.load(path)
        self.assertEqual(m.compare(w,x[:1]),(None,'need_views'))
        self.assertEqual(m.compare(w,x[:2,:1]),(None,'regions'))
        self.assertEqual(m.compare(w,x[:2])[1],'supported')
        x[1,2]=np.nan
        self.assertEqual(m.compare(w,x[:2]),(None,'regions'))

    def test_alternate_support_does_not_enable_primary(self):
        w={'direction':np.array([1.,0.]),'min_sim':.9,'diagnostic':[(np.array([0.,1.]),.9)]}
        a=np.eye(2)
        np.testing.assert_array_equal(m.support(w,a),[True,False])
        np.testing.assert_array_equal(m.expanded(w,a),[True,True])


if __name__=='__main__': unittest.main()
