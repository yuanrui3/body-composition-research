"""Synthetic checks for regional pooling, frame counts and paired comparisons."""
import unittest
import numpy as np
import model28 as v

from frame_count28 import trajectory,spread
from scaling28 import compare

class Checks(unittest.TestCase):
    def setUp(self):
        self.h=dict(known=np.ones(5,bool),std=np.ones((5,6)),geom=np.zeros((5,6)),
                    allowed=np.array([True,True,False]),center=np.zeros((5,1024)),scale=np.ones(5),
                    beta=np.zeros(5*(v.m.G+v.m.D+1)),bias=20.,bounds=[10,40],width=[7,8,8])
        self.x=np.zeros((4,*v.m.SHAPE))
        for i,row in enumerate(self.x):
            row[[0,2],0]=1.
            row[[0,2],7+i]=1.

    def test_frame_count_preserves_order_and_stops_on_ambiguity(self):
        ids=[1,2,5,6,9,10,11,15]
        selected=[1,5,10,15]
        order=spread(ids,selected)
        self.assertEqual(order[:4],selected)
        self.assertEqual(sorted(order),ids)
        x,y=self.x[:2]
        trace=trajectory(self.h,np.zeros(3),[x,x,np.zeros_like(x),y,None,x])
        np.testing.assert_array_equal(trace,[[20,1],[20,1],[20,1],[20,2]])
        x[2]=0
        self.assertTrue(np.isnan(trajectory(self.h,np.zeros(3),[x])[0,0]))

    def test_scaling_pairs_exclude_lost_and_gained_points(self):
        a=np.array([10,10,10,10,10,10,np.nan])
        b=np.array([12,12,12,12,12,np.nan,12])
        target=np.array([11,11,11,11,11,40,99])
        out=compare(a,b,target,np.ones(len(a),bool))
        self.assertEqual((out['both'],out['lost'],out['gained']),(5,1,1))
        self.assertEqual((out['before'],out['after']),(1,1))

    def test_clip_weights_and_duplicates(self):
        x=self.x
        row,used=v.pool(self.h,x,[0,0,0,1])
        self.assertEqual(len(used),4)
        np.testing.assert_allclose(row[0,7:11],[1/6,1/6,1/6,.5])
        y=x[[3,2,1,0,0,0]].copy()
        y[-1,0,8]=.001
        y[-1,0,0]=.99
        after,used=v.pool(self.h,y,[1,0,0,0,0,0])
        np.testing.assert_allclose(row,after)
        self.assertEqual(len(used),4)
        self.assertRaises(ValueError,v.pool,self.h,x,[0,1])

    def test_one_scale_one_view_and_bands(self):
        x=self.x[0]
        y=v.merge(self.h,x,x)
        out=v.decide(self.h,[10,0,0],[y],[0])
        self.assertEqual((out['pct'],out['used'],out['clips'],out['low'],out['high']),(22,1,1,13,31))
        self.h['bounds']=[10,21]
        self.assertEqual(v.decide(self.h,[10,0,0],[y],[0])['status'],'range')
        y[2]=0
        self.assertNotIn('pct',v.decide(self.h,[0,0,0],[y],[0]))
        y[0]=0
        self.assertEqual(v.decide(self.h,[0,0,0],[y],[0])['status'],'regions')


if __name__=='__main__':unittest.main()
