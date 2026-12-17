"""No studio records are required for the v10 residual branch tests."""
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import numpy as np

if __package__:
    from . import anchor
else:
    import anchor


class SideCorrection(TestCase):
    def setUp(self):
        self.side = np.random.default_rng(37).uniform(.1, .2, (106, 6))
        self.y = 20 + 40*(self.side[:, 1]-.15)
        self.front = {i: 20. for i in range(70)}
        self.model = anchor._fit(self.front, self.y, self.side, [10., 30.])

    def test_no_intercept_and_training_support(self):
        m = self.model
        self.assertEqual(anchor.apply(m, m['center'], 20.), (20., True))
        x = self.side[:70]
        z = (x-x.mean(0))/x.std(0)
        expected = np.linalg.solve(z.T@z+.30*70*np.eye(6), z.T@(self.y[:70]-20.))
        np.testing.assert_allclose(expected, m['coef'])
        self.assertEqual(m['low'], x.min(0).tolist())
        restored = json.loads(json.dumps(m, allow_nan=False))
        value, used = anchor.apply(restored, x[0], 20.)
        self.assertTrue(used)
        self.assertAlmostEqual(value, 20+z[0]@expected)
        self.y[70:] += 30
        self.side[70:] = .8
        self.assertEqual(m, anchor._fit(self.front, self.y, self.side, [10., 30.]))

    def test_abstention_and_fallback(self):
        m = self.model
        for x in (None, np.array(m['high'])+.01):
            self.assertEqual(anchor.apply(m, x, 20.), (20., False))
        narrow = dict(m, reference_range=[19.99999, 20.00001])
        self.assertEqual(anchor.apply(narrow, self.side[0], 20.), (20., False))
        with self.assertRaises(ValueError):
            anchor.apply(m, self.side[0], 50.)
        with self.assertRaises(ValueError):
            anchor.apply(m, [np.nan]*6, 20.)
        with self.assertRaises(ValueError):
            anchor.apply(dict(m, scale=[0.]*6), self.side[0], 20.)
        with self.assertRaises(ValueError):
            anchor.apply(dict(m, v10_sha256='invalid'), self.side[0], 20.)
        with self.assertRaises(ValueError):
            anchor._fit({i: 20. for i in range(39)}, self.y, self.side, [10., 30.])

    def test_exclude_both_folds_in_residual_fit(self):
        ids = np.arange(len(self.y))

        def trace(trial, train, test):
            self.assertFalse(np.intersect1d(train, test).size)
            self.assertEqual(len(set(train % 5)), 3)
            return {i: set(train % 5) for i in test}, []

        with patch.object(anchor, '_baseline', side_effect=trace) as call:
            predictions = anchor._crossfit(None, ids)
        self.assertEqual(call.call_count, 10)
        for f, inner in enumerate(predictions):
            self.assertEqual(set(inner), set(ids[ids % 5 != f]))
            for i, trained in inner.items():
                self.assertEqual(trained, set(range(5))-{f, i % 5})

    def test_paired_reports_only(self):
        y = np.full(106, 20.)
        sex = np.arange(106) % 2
        front = {i: 22. for i in range(28)}
        mixed = {i: 19. for i in front}
        report = anchor._summary(front, mixed, y, sex)
        self.assertEqual(report['all']['change']['ci95'], [-1., -1.])
        self.assertEqual(report['all']['change']['helped'], 28)
        self.assertEqual(report['women'], dict(n=14, total=53))
        self.assertEqual(report['men'], dict(n=14, total=53))
        with self.assertRaises(ValueError):
            anchor._summary(self.front, mixed, y, sex)

    def test_end_to_end_with_synthetic_front_scores(self):
        ids = np.arange(106)
        sex = (ids < 51).astype(int)
        trial = SimpleNamespace(s=SimpleNamespace(ids=ids))

        def score(_, train, test):
            # Missing front estimates stay missing irrespective of side support.
            return {i: 20. for i in test if i >= 6}, [10., 30.]

        with patch('builtins.print'), patch.object(anchor.trial10, 'Trial', return_value=trial), \
                patch.object(anchor, '_baseline', side_effect=score), \
                patch.object(anchor, '_verify', return_value='test'):
            report, weights = anchor.evaluate([], self.y, sex, self.side)
        json.dumps([report, weights], allow_nan=False)
        self.assertEqual(weights['n'], 100)
        self.assertEqual(report['correction_training_counts'], [80]*5)
        self.assertEqual(report['all_supported']['all']['n'], 100)
        used = report['side_used']['all']['n']
        self.assertTrue(15 < used < 100)
        self.assertEqual(report['all_supported']['all']['change']['unchanged'], 100-used)
        self.assertLess(report['all_supported']['all']['change']['mean'], 0)

    def test_real_baseline_required(self):
        with self.assertRaises(ValueError):
            anchor._verify(self.front, self.y, np.arange(106) % 2)
        with self.assertRaises(ValueError):
            anchor._baseline(None, np.arange(5), np.arange(2,7))
        with self.assertRaises(ValueError):
            anchor.evaluate([], self.y, np.r_[np.ones(51), np.zeros(55)], self.side[:105])
