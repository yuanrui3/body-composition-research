"""Synthetic tests only. Studio files are never read."""
from hashlib import sha256
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from v13 import girth


class Girth(TestCase):
    def setUp(self):
        rng = np.random.default_rng(1304)
        self.y = rng.uniform(10, 35, 106)
        self.sex = np.arange(106) < 51
        self.ratios = rng.uniform([.38, .53], [.49, .64], size=(106, 2))
        keys = [f'dummy_{i}' for i in range(106)]
        records = {}
        for i, key in enumerate(sorted(keys, key=lambda k: sha256(('paired3/' + k).encode()).digest())):
            w, h = self.ratios[i]
            records[key] = dict(fat=self.y[i], female=int(self.sex[i]), h=170., waist=w*170, hip=h*170)
        self.records = {k: records[k] for k in keys}
        profile = np.repeat(self.ratios[:, :1], 9, axis=1)
        profile[:, -2:] = self.ratios[:, 1:]
        # Circles of different diameters preserve the true waist/hip ratio.
        self.shapes = dict(canonical=np.repeat(profile[:, :, None], 2, axis=2),
                           binned=np.ones((106, 9, 2)), front=np.ones((106, 9)))

    def run_report(self):
        with patch.object(girth.trial10.capture.studio, 'cohort', return_value=self.records):
            return girth.evaluate(None, self.y, self.sex, self.shapes)

    def test_perimeter(self):
        d = np.array([[1., 1.], [2., 1.], [1., 2.]])
        p = girth.perimeter(d)
        self.assertAlmostEqual(p[0], np.pi)
        self.assertAlmostEqual(p[1], 4.84422411027)
        self.assertEqual(p[1], p[2])
        np.testing.assert_allclose(girth.perimeter(d*2), 2*p)

    def test_ratios_and_privacy(self):
        result = self.run_report()
        self.assertEqual(result['bootstrap'], 4000)
        self.assertNotIn('dummy_', json.dumps(result, allow_nan=False))
        for group, n in [('all', 106), ('women', 51), ('men', 55)]:
            raw = result['raw_waist_hip'][group]
            self.assertEqual(raw['n'], n)
            self.assertAlmostEqual(raw['scores']['canonical']['mae'], 0.)
            for outcome in ['waist_per_height', 'hip_per_height', 'raw_waist_hip']:
                r = result[outcome][group]
                for k in ['front', 'binned']:
                    delta = r['change']['canonical_minus_' + k]
                    self.assertLess(delta['ci95'][1], 0)
                    self.assertAlmostEqual(delta['mean'], r['scores']['canonical']['mae']
                                           - r['scores'][k]['mae'])

    def test_common_coverage_and_fixed_folds(self):
        self.shapes['canonical'][2, 3] = np.nan
        self.shapes['binned'][52] = np.nan
        self.shapes['front'][103] = np.nan
        out = self.run_report()
        self.assertEqual(out['folds'], [22, 21, 19, 20, 21])
        self.assertEqual(out['coverage']['all']['common'], 103)
        for key in ['waist_per_height', 'hip_per_height', 'raw_waist_hip']:
            self.assertEqual(out[key]['women']['n'], 50)
            self.assertEqual(out[key]['men']['n'], 53)

    def test_order_and_bad_inputs(self):
        original = self.y
        self.y = original[::-1]
        with self.assertRaises(ValueError):
            self.run_report()
        self.y = original
        self.sex = self.sex[::-1]
        with self.assertRaises(ValueError):
            self.run_report()
        self.sex = self.sex[::-1]
        self.shapes['front'][1, 2] = 0
        with self.assertRaises(ValueError):
            self.run_report()

    def test_suppression(self):
        self.shapes['canonical'][:45] = np.nan
        row = self.run_report()['hip_per_height']['women']
        self.assertEqual(row, {'total': 51, 'n': 6})
        self.shapes['front'][:] = np.nan
        out = self.run_report()
        self.assertEqual(out['reason'], 'insufficient_common_coverage')

    def test_fold_independence(self):
        x = self.shapes['canonical'][:, :, 0]
        folds = np.arange(106) % 5
        pred = girth.oof(x, self.ratios, folds)
        labels = self.ratios.copy()
        labels[folds == 1] += .2
        x = x.copy()
        x[1] += .5
        changed = girth.oof(x, labels, folds)
        np.testing.assert_allclose(changed[6::5], pred[6::5])
