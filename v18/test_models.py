"""Public synthetic checks of the two pilot paths."""
from pathlib import Path
import sys,unittest
import numpy as np
import study18 as study
import rgb18
import set17,oblique


class Geometry(unittest.TestCase):
    def test_supported_and_permutation(self):
        w=dict(center=np.full(6,.6),scale=np.ones(6),low=np.zeros(6),high=np.ones(6),
               avg=np.zeros(12),W=np.zeros((12,8)),b=np.zeros(8),skip=np.zeros((12,2)),
               V=np.zeros((8,2)),c=np.zeros(2),mean=22.,sd=4.,bounds=(5.,40.))
        rows=w['center']+np.array([-.01,.01,.005])[:,None]
        a=set17.predict(w,rows,oblique.pool(rows))
        self.assertIsNotNone(a)
        self.assertGreater(a[1],0)
        np.testing.assert_allclose(a,set17.predict(w,rows[::-1],oblique.pool(rows[::-1])))
        self.assertIsNone(set17.predict(w,rows[:1],oblique.pool(rows[:1])))

    def test_missing(self):
        w=dict(center=np.full(6,.6),scale=np.ones(6),low=np.zeros(6),high=np.ones(6),
               avg=np.zeros(12),W=np.zeros((12,8)),b=np.zeros(8),skip=np.zeros((12,2)),
               V=np.zeros((8,2)),c=np.zeros(2),mean=22.,sd=4.,bounds=(5.,40.))
        rows=np.tile(w['center'],(3,1))
        rows[:,2:5]=np.nan
        self.assertIsNotNone(set17.predict(w,rows,oblique.pool(rows)))
        rows[:,1]=np.nan
        self.assertIsNone(set17.predict(w,rows,oblique.pool(rows)))
        self.assertIsNone(set17.predict(w,rows,('013',np.ones(3)*100,2)))

    def test_backbone(self):
        if not rgb18.NET.exists():
            self.skipTest('Use local export for backbone test')
        cv2=rgb18.cv2
        net=cv2.dnn.readNetFromONNX(str(rgb18.NET))
        rgb=np.full((240,260,3),90,np.uint8)
        k=np.ones((33,4))
        k[11:13,:2]=[[160,40],[100,40]]
        k[23:25,:2]=[[160,160],[100,160]]
        p=np.ones(rgb.shape[:2],np.float32)
        patch=rgb18.crop(rgb,(k,p,.98,.98))
        self.assertAlmostEqual(np.linalg.norm(rgb18.embed(net,patch)),1.)
        self.assertIsNone(rgb18.crop(rgb,(k,0*p,.98,.98)))
        self.assertIsNone(rgb18.crop(rgb,None))

    def test_rgb_training_order_and_support(self):
        rng=np.random.default_rng(7)
        bags=[rng.normal(size=(4,48)) for i in range(36)]
        w=study.fit(bags,rng.normal(22,2,len(bags)))
        a=bags[1]
        self.assertIsNotNone(rgb18.predict(w,a))
        self.assertAlmostEqual(rgb18.predict(w,a),rgb18.predict(w,a[::-1]))
        self.assertIsNone(rgb18.predict(w,a[:1]))
        self.assertIsNone(rgb18.predict(w,np.ones_like(a)*np.nan))
        self.assertIsNone(rgb18.predict(w,np.tile(-100*w['direction'],(2,1))))


if __name__=='__main__':
    unittest.main()
