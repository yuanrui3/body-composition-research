"""Synthetic tests for v13 on v10. No participant records or media required."""
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from v13 import evaluation as ev


class ShapeCorrection(TestCase):
    def setUp(self):
        self.x = np.random.default_rng(138).uniform(.12, .24, (106, 6))
        self.y = 20+60*(self.x[:, 0]-.18)
        self.sex = (np.arange(106)<51).astype(int)
        self.front = {i: 20. for i in range(70)}
        self.bounds = [10.,30.]
        self.digest = ev.trial10.v9.digest(ev.trial10.OUT/'weights.json')

    def fit(self, x):
        return ev._fit(self.front, self.y, x, self.bounds, 'primary', self.digest)

    def test_reproduces_v12_on_six_widths(self):
        m, n = self.fit(self.x)
        original = ev.anchor._fit(self.front, self.y, self.x, self.bounds)
        self.assertEqual(n, 70)
        for key in ('coef','center','scale','low','high'):
            np.testing.assert_allclose(m[key],original[key],rtol=0.,atol=1e-12)
        for x in [self.x[0], self.x[89], self.x[70], np.ones(6), None]:
            self.assertEqual(ev.apply(m,x,20.), ev.anchor.apply(original,x,20.))
        self.assertEqual(ev.apply(m,m['center'],20.), (20.,True))

    def test_training_rows_only_and_missing_profiles(self):
        x = self.x[:,:3].copy()
        x[:30,2] = np.nan
        m,n = self.fit(x)
        self.assertEqual(n,40)
        self.assertEqual(m['n'],40)
        self.assertEqual(m['center'],x[30:70].mean(0).tolist())
        x[70:,:] = .99
        self.y[70:] += 10
        self.assertEqual(self.fit(x)[0], m)
        x[30] = np.nan
        self.assertEqual(self.fit(x),(None,39))
        self.assertEqual(self.fit(np.ones_like(self.x)),(None,70))

    def test_range_guard_and_model_checks(self):
        m, _ = self.fit(self.x)
        m = json.loads(json.dumps(m,allow_nan=False))
        for x in [None, [np.nan]*6, [1.]*6]:
            self.assertEqual(ev.apply(m,x,20.),(20.,False))
        self.assertEqual(ev.apply(None,self.x[0],20.),(20.,False))
        self.assertEqual(ev.apply(dict(m,reference_range=[19.9999,20.0001]),self.x[0],20.),
                         (20.,False))
        for change in (dict(v10_sha256='wrong'),dict(n=39),dict(scale=[0.]*6),
                       dict(schema='wrong'),dict(research_only=False),dict(penalty=.1),
                       dict(reference_range=[21.,26.]),dict(coef=[np.nan]*6)):
            with self.assertRaises(ValueError):
                ev.apply(dict(m,**change),self.x[0],20.)
        for x in (self.x[0,:5], np.full(6,np.inf)):
            with self.assertRaises(ValueError):
                ev.apply(m,x,20.)

    def test_sex_interaction_and_small_cells(self):
        base = SimpleNamespace(front=self.front, sex=self.sex, y=np.full(106,22.))
        # All women improve by 2 points and all men worsen by 1.
        pred = {i:22. if self.sex[i] else 19. for i in self.front}
        out = ev._summary(base,pred)
        self.assertEqual(out['all']['change']['helped'],51)
        self.assertEqual(out['all']['change']['hurt'],19)
        self.assertEqual(out['women']['change']['ci95'],[-2.,-2.])
        self.assertEqual(out['women']['signed_shift']['mean'],2.)
        self.assertEqual(out['men']['scores']['v13']['bias'],-3.)
        self.assertEqual(out['women_minus_men_change'],dict(mean=-3.,ci95=[-3.,-3.]))
        small = ev._summary(base,{i: pred[i] for i in range(65)})
        self.assertEqual(small['men'], dict(n=14,total=55))
        self.assertNotIn('women_minus_men_change',small)

    def test_shared_crossfit_and_fixed_coverage(self):
        ids=np.arange(106)
        trial=SimpleNamespace(s=SimpleNamespace(ids=ids))

        def score(_, train, test):
            self.assertFalse(set(train%5)&set(test%5))
            # All adults below index six fail the v10 screen.
            return {i:20. for i in test if i>=6}, self.bounds

        variants = dict(primary=self.x, no_shape=np.full((106,2),np.nan),
                        partial=self.x[:,:2].copy())
        variants['partial'][6:11] = np.nan
        with patch('builtins.print'), patch.object(ev.trial10,'Trial',return_value=trial), \
                patch.object(ev.anchor,'_baseline',side_effect=score) as called, \
                patch.object(ev.anchor,'_verify',return_value=self.digest) as checked:
            base = ev.prepare([],self.y,self.sex)
            report, weights = ev.evaluate_cached(base,variants)
            repeated, fits = ev.evaluate_cached(base,{'primary':self.x})
        self.assertEqual(called.call_count,15)
        checked.assert_called_once()
        self.assertEqual(repeated['variants']['primary'],report['variants']['primary'])
        self.assertEqual(fits['primary'],weights['primary'])
        json.dumps((report,weights),allow_nan=False)
        self.assertEqual(weights['primary']['n'],100)
        self.assertEqual(weights['partial']['n'],95)
        self.assertIsNone(weights['no_shape'])
        first = report['variants']['primary']
        self.assertEqual(first['correction_training_counts'],[80]*5)
        self.assertEqual(report['variants']['partial']['correction_training_counts'],[76]*5)
        self.assertEqual(report['variants']['partial']['fallback_counts']['shape_unavailable'],5)
        miss = report['variants']['no_shape']
        self.assertEqual(miss['shape_used']['all']['n'],0)
        self.assertEqual(miss['all_supported']['all']['change']['unchanged'],100)
        self.assertEqual(first['all_supported']['all']['n'],100)
        self.assertEqual(first['all_supported']['women']['n'],45)
        self.assertLess(first['all_supported']['women']['change']['mean'],0)
        self.assertEqual(first['shape_used']['all']['n']+sum(first['fallback_counts'].values()),100)
        for f,row in enumerate(base.inner):
            self.assertFalse(any(i%5==f for i in row))

    def test_input_validation(self):
        for x in (self.x[:-1],self.x[:,0],self.x[:,:0],self.x*np.inf):
            with self.assertRaises(ValueError):
                ev.evaluate([],self.y,self.sex,{'bad':x})
        with self.assertRaises(ValueError):
            ev.evaluate([],self.y,self.sex,{})
        with self.assertRaises(ValueError):
            ev.evaluate([],self.y,1-self.sex,{'shape':self.x})
        with self.assertRaises(ValueError):
            ev.evaluate([],self.y[:-1],self.sex,{'shape':self.x})
