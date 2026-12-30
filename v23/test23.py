"""Synthetic, file-independent tests of the variance penalty and prediction rules."""
import unittest
import numpy as np
import model23 as m
import predict23 as predict
import study23 as s


class Tests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(230)
        self.y = self.rng.normal(20,4,18)
        self.ids = np.repeat(np.arange(18),[2,3,4]*6)
        self.x = self.rng.normal(size=(len(self.ids),6,4))
        self.x /= np.linalg.norm(self.x,axis=-1,keepdims=True)

    def test_direct_solution(self):
        def encode(name):
            return m.encode(m.prep(self.x,self.ids,name),self.x)
        x,z = encode('full'),encode('angles')
        self.assertEqual(z.shape,(len(x),15))
        for penalty in (0,1):
            fit = m.Fit(x,self.ids,self.y,penalty)
            a,b = fit.solve(z)
            rows = np.column_stack([x,.5*z])
            means = np.stack([rows[self.ids==j].mean(0) for j in range(18)])
            gram = means.T @ means
            for j in range(18):
                d = rows[self.ids==j] - means[j]
                gram += penalty*d.T @ d/len(d)
            beta = np.linalg.solve(gram+18*m.RIDGE*np.eye(len(gram)),means.T @ (self.y-self.y.mean()))
            np.testing.assert_allclose(np.r_[fit.x.T @ a,2*b],beta,atol=1e-9)
            np.testing.assert_allclose(fit.solve(z,np.arange(18))[0],a,atol=1e-10)

    def test_extra_frames_do_not_reweight(self):
        x = m.regional(self.x,'pool')
        derived = []
        for ii in (np.arange(len(x)),np.r_[np.arange(len(x)),0,1]):
            fit = m.Fit(x[ii],self.ids[ii],self.y,1)
            derived.append(fit.x.T @ fit.solve()[0])
        np.testing.assert_allclose(*derived,atol=1e-10)

    def test_pca(self):
        p = m.prep(self.x,self.ids,'contrast')
        np.testing.assert_allclose(p['axes'] @ p['axes'].T,np.eye(8),atol=1e-9)
        self.assertEqual(m.encode(p,self.x).shape,(len(self.ids),8))
        with self.assertRaises(ValueError):
            m.groups(self.x[:,0],np.arange(len(self.x)))

    def test_calibration_selection(self):
        p = np.linspace(15,30,40)
        z = s.selection(p,p)
        self.assertAlmostEqual(z['slope'],1)
        self.assertEqual(z['null_mean'],0)
        q = s.selection(p,p+np.tile([-3.,3.],20))
        self.assertGreater(q['null_mean'],0)

    def test_gates(self):
        v = dict(beta=np.zeros((6,1024)),bias=20.,bases=np.zeros((6,24,1024)),
                 direction=np.zeros(1024),min_sim=-1.,bounds=[10,30])
        w = dict(bias=19.,beta=np.zeros(6144),gamma=np.zeros(15),
                 full_center=np.zeros(6144),full_scale=np.ones(6144),
                 angles_center=np.zeros(15),angles_scale=np.ones(15))
        x = self.rng.normal(size=(4,6,1024))
        self.assertEqual(predict.compare(v,w,x)['v23'],19.)
        self.assertEqual(predict.compare(v,w,x[:1])['status'],'need_views')
        self.assertEqual(predict.compare(v,w,x[[1,1]])['status'],'duplicate')
        w['bias']=9.
        self.assertEqual(predict.compare(v,w,x)['status'],'adjusted_range')
        v['min_sim']=.9
        self.assertEqual(predict.compare(v,w,x)['status'],'appearance')


if __name__=='__main__':
    unittest.main()
