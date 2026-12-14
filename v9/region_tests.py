"""Synthetic tests for masking, participant splits, inference safety and reproducibility."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import regions
import bands
import region_study as study
import predict
import experiment_tests


def synthetic():
    rows,y = experiment_tests.artificial_cohort()
    for i,frames in enumerate(rows):
        for f in frames:
            for r in f.values():
                r.update(reasons=[],native_count=0,partial=[None]*6,passed_sizes=5)
        if i%3:
            p = frames[0]['full']['portrait']
            r = dict(portrait=None,contour=None,primary=False,passed_sizes=0,native_count=3,
                     partial=[None]*3+list(p[3:6]+.01),reasons=['arm_crossing'])
            frames.append(dict(full=r,crop=r))
    return rows,y


class RegionTests(unittest.TestCase):
    def test_transform_disagreement_and_missingness(self):
        a = np.full((4,5,6),.6)
        a[2,2:,0] = np.nan
        a[1,:,1] += .10
        a[0,:2,2] = np.nan
        self.assertEqual(regions.merge(a),[None,None,.6,.6,.6,.6])
        self.assertEqual(regions.merge([a[0],None]),[None]*6)

    def test_drop_out_of_range_bands_before_counting(self):
        p = np.array([[.6,.9,.4,.9,.9,.9],[.6,.6,.9,.9,.9,.9]])
        x = bands.trim(p,dict(low=[.5]*6,high=[.8]*6))
        self.assertEqual(x.shape,(1,6))
        self.assertEqual(int(np.isfinite(x).sum()),2)
        a = np.arange(23,dtype=float)
        b,m = bands.blend(a,np.repeat(x,12,axis=0),2)
        np.testing.assert_array_equal(m,[True,True,False,False,False,False])
        np.testing.assert_array_equal(b[2:],a[2:])
        np.testing.assert_allclose(b[:2],[.2,1-.4/3])
        np.testing.assert_array_equal(b,bands.blend(a,x,2)[0])
        np.testing.assert_array_equal(a,bands.blend(a,np.empty((0,6)),2)[0])

    def test_no_range_recycling_or_ambiguous_inputs(self):
        row = dict(reasons=[],portrait=[1]*12,partial=[.6]*6)
        self.assertEqual(len(bands.collect([row])),0)
        for reason in ['duplicate_input','multiple_people']:
            with self.assertRaises(ValueError):
                bands.collect([row,dict(row,reasons=[reason])])
            self.assertIsNone(predict.session([dict(row,reasons=[reason])],'crop')['candidate'])

    def test_residual_adult_weight(self):
        r = dict(i=0,baseline=22.,change=np.arange(6,dtype=float))
        p = dict(i=1,baseline=21.,change=np.arange(6,dtype=float)*.7)
        y = np.array([24.,19.])
        np.testing.assert_allclose(bands.train([r,p],y)['coef'],bands.train([r]*3+[p],y)['coef'])
        null = dict(r,change=np.zeros(6))
        self.assertEqual(bands.train([null],y)['coef'],[0.]*6)

    def test_geometry_only_and_duplicate_guard(self):
        with TemporaryDirectory() as tmp:
            a = np.arange(1200,dtype=np.uint8).reshape(20,20,3)
            paths = [Path(tmp)/f'{i}.png' for i in range(2)]
            for p,x in zip(paths,[a,a[:,::-1]]):
                Image.fromarray(x).save(p)
            dummy = dict(contour=None,partial=[None]*6,reasons=[])
            with (patch.object(regions,'measure',return_value=dummy),
                  patch.object(predict,'load',side_effect=AssertionError)):
                self.assertEqual(predict.analyze(paths[:1],detector=True)['status'],'geometry_only')
                with self.assertRaises(ValueError):
                    predict.analyze(paths,research=True,framing='crop')
                result = predict.analyze(paths,research=True,same_session=True,framing='crop',detector=True)
                self.assertEqual(result['reason'],'duplicate_input')
                self.assertNotIn(str(tmp),json.dumps(result))

    def test_held_out_labels_do_not_change_correction(self):
        rows,y = synthetic()
        trial = study.Trial(rows,y)
        test = trial.study.ids[::5]
        train = np.setdiff1d(trial.study.ids,test)
        fit,w = trial.fit(train)
        old = trial.predict(fit,test,w,True)
        self.assertGreater(w['contributors'],0)
        self.assertTrue(any(r['used'] for r in old[0]))
        changed = y.copy()
        changed[test] += 18.
        second = study.Trial(rows,changed)
        alt,other = second.fit(train)
        np.testing.assert_equal((fit,w),(alt,other))
        np.testing.assert_equal(old,second.predict(alt,test,other,True))
        for r in old[0]:
            if not r['used']:
                self.assertEqual(r['baseline'],r['learned'])
                self.assertEqual(r['baseline'],r['fixed'])

    def test_decline_unvalidated_or_broken_model(self):
        report = dict(crop=dict(session={'all':dict(n=100,vs_mean=dict(learned=dict(ci95=[-3,-1]))),
                                         'supplemented':dict(n=39)}))
        self.assertFalse(predict.evidence_ok(report,'crop'))
        report['crop']['session']['supplemented'] = dict(n=80,vs_mean=dict(learned=dict(ci95=[-2,.1])))
        self.assertFalse(predict.evidence_ok(report,'crop'))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'region_weights.json').write_text(json.dumps(dict(schema='v9-region-1')))
            (root/'study.json').write_text(json.dumps(dict(schema='v9-studio-1',weights_sha256='abc')))
            with self.assertRaises(ValueError):
                predict.load(root)


if __name__ == '__main__':
    unittest.main()
