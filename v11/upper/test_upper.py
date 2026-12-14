from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import shoulders as s
import analyze as a


class ShoulderStudy(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((182,321,3), np.uint8)
        self.mask = np.zeros(self.rgb.shape[:2], np.float32)
        self.mask[:,80:241] = 1
        self.k = np.ones((33,4),float)
        self.k[11:17,:2] = [[220,40],[100,40],[220,120],[100,120],[220,155],[100,155]]

    def score(self, mass=False):
        return s.observe(self.rgb, (self.k,self.mask,1.,1.), mass=mass)

    def test_no_hip_or_face_inputs(self):
        for mass in [True,False]:
            x,r = self.score(mass)
            self.assertEqual(r, 'ok')
            self.k[17:]=np.nan
            self.k[:11]=np.nan
            np.testing.assert_array_equal(x,self.score(mass)[0])

    def test_image_border_not_an_edge(self):
        self.mask[:,80:] = 1
        for mass in [True, False]:
            self.assertIsNone(self.score(mass)[0])
        self.mask[:,80:309] = 1
        self.mask[:,309:] = 0
        self.assertIsNone(self.score()[0])

    def test_ambiguity_veto(self):
        x = self.score()
        bad = s.observe(self.rgb,None,ambiguous=True)
        self.assertIsNone(s.consensus([x]*4+[bad])['features'])

    def test_scale_agreement_required(self):
        x = self.score()
        self.assertEqual(s.consensus([x]*4+[(x[0]+.22,'ok')])['reason'],'scale_disagreement')
        self.assertEqual(s.consensus([(None,'no_pose')]+[x]*4)['reason'],'no_pose')
        self.assertIsNone(s.consensus([x]*2+[(None,'no_pose')]*3)['features'])

    def test_turned_and_crossed(self):
        self.k[13,0]=185
        self.assertEqual(self.score()[1],'crossing')
        self.k[[11,12]]=self.k[[12,11]]
        self.assertEqual(self.score()[1],'small_or_turned')

    def test_crossfit_keeps_all_crops_together(self):
        r=np.random.default_rng(7)
        n=100
        y=r.uniform(10,40,n)
        data={k:r.uniform(.7,1.2,(n,len(s.FIELDS))) for k in a.TRAIN}
        f=np.arange(n)%5
        pred,base,_=a.crossfit(data,y,f)
        y[f==1] += 13
        pred2,base2,_=a.crossfit(data,y,f)
        for k in a.TRAIN:
            np.testing.assert_equal(pred[k][f==1],pred2[k][f==1])
        np.testing.assert_equal(base[f==1],base2[f==1])

    def test_distinct_inputs_only(self):
        x=np.ones((60,len(s.FIELDS)))
        x[::2]=np.nan
        model=a.train_upper({k:x for k in a.TRAIN},np.arange(60.),np.ones(60,bool))
        self.assertEqual(model['n'],30)
        self.assertEqual(model['views'],90)
        self.assertAlmostEqual(model['intercept'],30.)

    def test_saved_evidence(self):
        if not (a.HERE/'results.json').exists():
            self.skipTest('No saved study in this checkout')
        report=a.load(a.HERE/'results.json')
        for arm in ('area','connected'):
            res=report[arm]
            self.assertEqual(res['field']['ara']['images'],299)
            self.assertEqual(set(res['field']), {'ara','development','held_out'})
            self.assertEqual(res['studio']['displaced']['all']['geometry'],0)
            self.assertEqual(res['studio']['primary']['all']['v7_vs_constant']['n'],0)
            self.assertEqual(res['studio']['primary']['all']['new_vs_constant'],
                             res['studio']['primary']['all']['shoulder_vs_constant'])
            self.assertEqual(res['studio']['primary']['all']['offered'],106)
            self.assertEqual(res['split_sensitivity']['nonempty'],30)
            self.assertFalse(a.load(a.HERE/(arm+'_weights.json'))['deployed'])
        self.assertEqual(report['original_ara_torso'],4)
        self.assertEqual(report['area']['studio']['primary']['all']['new_vs_constant']['n'],45)
        self.assertEqual(a.load(a.HERE/'repeat.json')['area']['ara']['both_in_feature_range'],17)


if __name__=='__main__':
    unittest.main()
