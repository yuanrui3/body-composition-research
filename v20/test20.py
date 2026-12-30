import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import check_grad
import model20 as m
import coverage20 as cov
from predict20 import opinions


class Checks(unittest.TestCase):
    def test_objective(self):
        rng=np.random.default_rng(2)
        z=rng.normal(size=(10,4))
        y=np.arange(10.)
        t=rng.normal(size=4)
        for pp in [None,m.pairs(y)]:
            fun=lambda x:m.objective(x,z,y,pp)
            self.assertLess(check_grad(lambda x:fun(x)[0],lambda x:fun(x)[1],t),1e-5)
        i,j,sign=m.pairs(np.array([5,6,7,3]))
        np.testing.assert_array_equal(sign,[-1,1,1,1])

    def test_votes(self):
        self.assertEqual(m.adjust(17,{'15-20/low':4,'20-25/low':10}),17)
        self.assertAlmostEqual(m.adjust(17,{'15-20/low':8}),18)
        self.assertAlmostEqual(m.adjust(20,{'20-25/high':8}),19)
        self.assertLess(m.adjust(17,{'15-20/low':300}),19)
        with TemporaryDirectory() as folder:
            p=Path(folder)/'opinions.json'
            for version,value in [('v19',1),('v20-opinions-1',-2),('v20-opinions-1',True)]:
                p.write_text(json.dumps(dict(schema=version,counts={'10-15/low':value})))
                with self.assertRaises(ValueError): opinions(p)
            p.write_text(json.dumps(dict(schema='v20-opinions-1',counts={'10-15/high':5})))
            self.assertEqual(opinions(p),{'10-15/high':5})

    def test_prediction(self):
        x=np.random.default_rng(17).normal(size=(20,3,4))
        y=np.arange(20.)
        w=m.fit(x,y)
        w.update(direction=np.zeros(4),min_sim=0)
        self.assertEqual(m.compare(w,x[:1])[1],'need_views')
        self.assertEqual(m.compare(w,x[:2,:1])[1],'regions')
        v=x[6:9]
        np.testing.assert_allclose(m.compare(w,v)[0],m.raw(w,v.mean(0)))
        w['min_sim']=1
        self.assertEqual(m.compare(w,v)[1],'appearance')
        w.update(min_sim=0,bounds=[90,91])
        self.assertEqual(m.compare(w,v)[1],'range')
        v[0,1]=np.nan
        self.assertEqual(m.compare(w,v)[1],'regions')

    def test_support_requires_same_anchor(self):
        a=np.ones((3,2,2,4))
        a[0,0,1]=a[0,1,0]=np.nan
        a[1,1]=0
        r=(np.ones(4),1.)
        out=cov.field(a,[r,r])
        self.assertEqual(out['repeated'],2)
        self.assertEqual(out['support_repeated'],1)
        self.assertIsNone(cov.support(np.ones((11,4))))


if __name__=='__main__': unittest.main()
