"""Tests for the independent supervised RGB experiment."""
import json
import unittest
import numpy as np
from vein_learn import COLUMNS,PER_CLASS,WEIGHTS,features,fit,folds,predict,stack,train_samples


class VesselLearnerTests(unittest.TestCase):
    def test_disjoint_participants(self):
        rows=[(person,side,part) for person in range(2)
               for side in ['left','right'] for part in ['arms','hands']]
        splits=list(folds(rows))
        self.assertEqual(len(splits),2)
        self.assertEqual(sorted(i for _,test in splits for i in test),list(range(8)))
        for train,test in splits:
            self.assertEqual(len(train),4)
            self.assertFalse(set(rows[i][0] for i in train)&set(rows[i][0] for i in test))
        with self.assertRaises(ValueError):list(folds(rows[:4]))

    def test_training_scaler(self):
        rng=np.random.default_rng(0)
        x=rng.normal(size=(100,len(COLUMNS)))
        y=x[:,0]>0
        w=fit([(x,y)])
        np.testing.assert_allclose(w['center'],x.mean(0))
        a=predict(x,w)
        self.assertGreater(a[y].mean(),a[~y].mean())
        stored=json.loads(json.dumps(w,allow_nan=False))
        np.testing.assert_array_equal(predict(x,stored),a)
        self.assertFalse(w['calibrated_probability'])

    def test_pixel_balance(self):
        x=np.ones((6,6,len(COLUMNS)))
        y=np.eye(6,dtype=bool)
        x[:,:,0]=y
        a,b=train_samples(x,y,88)
        np.testing.assert_array_equal(a[:,0],b)
        self.assertEqual(b.sum(),PER_CLASS)
        self.assertEqual(len(b),PER_CLASS*2)
        with self.assertRaises(ValueError):train_samples(x,np.zeros_like(y),88)

    def test_inference(self):
        for a in [None, np.zeros((40,40,3),np.uint8), np.ones((27,32,3),np.uint8)]:
            self.assertIsNone(features(a)['vein_score'])
        rgb=np.random.default_rng(143).integers(80,200,(65,77,3),dtype=np.uint8)
        self.assertEqual(stack(rgb).shape,(65,77,54))
        answer=features(rgb)
        self.assertTrue(0<answer['vein_score']<1)
        json.dumps(answer,allow_nan=False)
        weights=json.loads(WEIGHTS.read_text())
        self.assertEqual(weights['train_images'],8)
        self.assertEqual(weights['sampled_pixels'],32768)


if __name__=='__main__':unittest.main()
