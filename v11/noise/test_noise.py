"""Synthetic unit tests and checks on the aggregate results only."""
import json
import unittest

import numpy as np

if __package__:
    from . import study
else:
    import study


class NoiseTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(257)
        self.panel = study.Panel(np.tile([0, 0, 1, 1], 4), np.repeat([1, 2], 8),
                                 np.tile([1, 2], 8), np.repeat([[.42], [.60]], 8, axis=0), {})
        self.source = study.Source(np.array([1, 2, 3, 4]),
                                   np.array([[.4, .5], [.41, .55], [.6, .6], [.61, .65]]), {})

    def test_upper_ablation(self):
        rows = [(self.rng.uniform(.3, 1.1, (3, 24)), self.rng.uniform(.3, .7, 3))
                for _ in range(20)]
        fit = study.upper_fit(rows)
        x = rows[0][0].copy()
        expected = study.bodym.encode(fit, x)
        x[:, 8:] *= 2
        np.testing.assert_allclose(study.bodym.encode(fit, x), expected, atol=1e-12)

    def test_fixed_ridge_held_out_and_waist_perturbed_once(self):
        h = self.rng.uniform(145, 190, 60)
        waist = self.rng.uniform(70, 120, 60)
        x = np.c_[h, waist, waist/h]
        y = self.rng.normal(30, 8, 60)
        fold = np.arange(60) % 5
        fitted = study.model(x, y, fold, waist_cm=1, waist_ratio=2)
        sel = fold == 1
        x[sel, 1] += .023*h[sel]
        x[sel, 2] += .023
        y[sel] += 30
        alt = study.model(x, y, fold, waist_cm=1, waist_ratio=2)
        np.testing.assert_allclose(alt.error[sel]+30, fitted.error[sel]+.023*fitted.gradient[sel, 0])
        np.testing.assert_allclose(alt.gradient[sel], fitted.gradient[sel])

    def test_person_weighting_and_conditional_variance(self):
        vals = np.repeat([1., 3., 6., 10.], self.source.counts)
        m = np.broadcast_to(vals, (16, len(vals)))
        exact = study.integrate(self.panel, self.source, m)
        np.testing.assert_allclose(exact.target, 5.)
        self.assertAlmostEqual(np.sum(exact.source[:, 0]**2), np.var([1, 3, 6, 10], ddof=1)/4)
        bins = study.integrate(self.panel, self.source, m, condition='waist')
        np.testing.assert_allclose(bins.target, np.repeat([2., 8.], 8))
        self.assertAlmostEqual(np.sum(bins.source[:, 0]**2), (1+4)/4)
        contrast = self.panel.summary(bins-bins)
        self.assertEqual(contrast['All']['ci95'], [0, 0])

    def test_coupled_draw_never_separates_waist_and_hip(self):
        v = np.arange(10)*.02
        perturb = np.c_[v, -v]
        paired = study.Effect(np.ones(16), np.ones((16, 2)))
        draw = study.simulate(paired, self.source, perturb, 100)
        self.assertAlmostEqual(draw['mae'], 1)
        self.assertAlmostEqual(draw['assignment_sd'], 0)

    def test_bad_perturbations(self):
        with self.assertRaises(ValueError):
            study.Source(np.array([3]), np.ones((1, 2)), {'m': np.full((3, 2), np.nan)})
        with self.assertRaises(ValueError):
            study.integrate(self.panel, self.source, np.ones((16, 4)))

    def test_shape_bins_use_ratio_of_circumferences(self):
        ratios = np.array([[.44, .60], [.49, .60], [.52, .60], [.55, .60]])
        np.testing.assert_array_equal(study.strata(ratios, 'shape'), np.arange(4))
        np.testing.assert_array_equal(study.strata(ratios*.87, 'shape'), np.arange(4))

    def test_aggregate_coverage_and_numerical_crosscheck(self):
        doc = json.loads((study.HERE/'results.json').read_text())
        self.assertEqual(doc['nhanes']['train_2011_16'], 9281)
        for key, n in [('testA', 87), ('testB', 335)]:
            split = doc[key]
            self.assertEqual(split['source']['people'], n)
            for panel, model, count in [('temporal', 'size', 2426), ('hip_cv', 'waist_hip', 2424)]:
                self.assertEqual(split[panel]['n']['All'], count)
                m = split[panel]['models'][model]
                exact = m['shared']['mae']['All']['mean']
                mc = m['shared']['monte_carlo']
                self.assertLess(abs(exact-mc['mae']), 5*mc['assignment_sd']/np.sqrt(mc['draws']))
                diff = m['shared']['change_from_clean']['All']
                self.assertAlmostEqual(exact-m['clean']['mae']['All']['mean'], diff['mean'])
                self.assertLess(diff['ci95'][0], diff['mean'])
                self.assertGreater(diff['ci95'][1], diff['mean'])


if __name__ == '__main__':
    unittest.main()
