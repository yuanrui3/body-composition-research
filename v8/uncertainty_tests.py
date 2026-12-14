"""Synthetic tests for person-level calibration. No study records needed."""
import json
import unittest

import numpy as np

import uncertainty as u


class Calibration(unittest.TestCase):
    def setUp(self):
        self.p = np.linspace(12., 31., 20)
        self.d = np.tile([1., .8, .5], (len(self.p), 1))

    def test_affine_and_json_round_trip(self):
        y = self.p+3.
        m = json.loads(json.dumps(u.fit(self.p, y, self.d), allow_nan=False))
        adjusted, s = u.predict(m, self.p, self.d)
        np.testing.assert_allclose(adjusted, y)
        np.testing.assert_allclose(s, 1.)
        self.assertEqual(m['slope'], 1.)
        self.assertEqual(m['n'], len(y))
        self.assertEqual(u.radii(y, adjusted, s), dict(constant=0., adaptive=0.))

    def test_shrinkage_and_constant_predictions(self):
        y = self.p + .4*(self.p-self.p.mean())
        m = u.fit(self.p, y, self.d)
        self.assertTrue(1. < m['slope'] < 1.4)
        p = np.full_like(y, 23.)
        m = u.fit(p, y, self.d)
        adjusted, s = u.predict(m, p[:1], self.d[:1])
        self.assertEqual(m['slope'], 1.)
        np.testing.assert_allclose(adjusted, [y.mean()])
        np.testing.assert_allclose(s, [1.])

    def test_adaptive_scale_learns_error_magnitude_and_stays_bounded(self):
        d = self.d.copy()
        d[:, 0] = np.repeat([.01, 4.], 10)
        p = np.full(20, 25.)
        y = p + d[:, 0]*np.tile([-1., 1.], 10)
        m = u.fit(p, y, d)
        d[-1, 0] = 500.
        adjusted, s = u.predict(m, p, d)
        np.testing.assert_allclose(adjusted, p)
        self.assertTrue(u.MIN_SCALE <= s[0] < 1. < s[10] < s[-1] == u.MAX_SCALE)
        for i in (0, 10, 19):
            single, scale = u.predict(m, p[[i]], d[[i]])
            np.testing.assert_allclose(single, adjusted[[i]])
            np.testing.assert_allclose(scale, s[[i]])

    def test_fit_is_order_invariant_and_does_not_use_interval_labels(self):
        d = self.d.copy()
        d[:, 0] = np.arange(20)/10
        y = self.p + np.sin(self.p)
        m = u.fit(self.p, y, d)
        b = u.fit(self.p[::-1], y[::-1], d[::-1])
        pred, scales = u.predict(m, self.p, d)
        np.testing.assert_allclose(u.predict(b, self.p, d), [pred, scales])
        before = json.dumps(m)
        q = u.radii(y, pred, scales)
        changed = u.radii(y+10., pred, scales)
        self.assertNotEqual(q, changed)
        self.assertEqual(before, json.dumps(m))

    def test_rank_uses_n_plus_one_and_adaptive_scores(self):
        errors = np.arange(1., 21.)[::-1]
        scale = np.where(errors > 10, 2., 1.)
        q = u.radii(errors, np.zeros(20), scale)
        self.assertEqual(q, dict(constant=19., adaptive=10.))
        self.assertEqual(u.radii(errors[:9], np.zeros(9), np.ones(9))['constant'], 20.)
        with self.assertRaises(ValueError):
            u.radii(errors[:8], np.zeros(8), np.ones(8))

    def test_each_position_once_as_the_new_adult(self):
        # For 20 distinct scores and every possible choice of the unseen
        # position, exactly 18 should fall inside each 90% interval.
        errors = np.arange(1., 21.)
        scales = np.linspace(1.9, .6, 20)
        counts = dict(constant=0, adaptive=0)
        for i in range(len(errors)):
            held_in = np.arange(len(errors)) != i
            q = u.radii(errors[held_in], np.zeros(19), scales[held_in])
            counts['constant'] += int(errors[i] <= q['constant'])
            counts['adaptive'] += int(errors[i] <= q['adaptive']*scales[i])
        self.assertEqual(counts, dict(constant=18, adaptive=18))

    def test_reject_invalid_input_and_serialized_weights(self):
        m = u.fit(self.p, self.p, self.d)
        for bad in [dict(slope=0.), dict(target_mean=float('nan')), dict(n=19),
                    dict(center=[1., 1.2, 1.]), dict(scale=[1., 0., 1.]),
                    dict(coef=[1., 2.]), dict(fields=list(reversed(m['fields']))),
                    dict(raw_mean=True), dict(coef=[float('inf'), 0., 0.])]:
            with self.assertRaises(ValueError):
                u.validate(dict(m, **bad))
        for size in (0, 19):
            with self.assertRaises(ValueError):
                u.fit(self.p[:size], self.p[:size], self.d[:size])
        for d in [self.d[:1], self.d[:, :2], -self.d, self.d*np.nan]:
            with self.assertRaises(ValueError):
                u.predict(m, self.p, d)
        for level in (0, 1, float('nan'), .999):
            with self.assertRaises(ValueError):
                u.radii(self.p, self.p, np.ones(20), level)
        with self.assertRaises(ValueError):
            u.radii(self.p, self.p, np.zeros(20))


if __name__ == '__main__':
    unittest.main()
