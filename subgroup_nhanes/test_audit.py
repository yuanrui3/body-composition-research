"""Synthetic checks, plus regression checks on non-identifying aggregate counts."""
import json
import unittest

import numpy as np

if __package__:
    from .audit import Design, HERE, models, standardized
else:
    from audit import Design, HERE, models, standardized


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.design = Design(np.repeat([1, 2], 60), np.tile([1, 2], 60))
        self.sex = np.tile([0, 0, 1, 1], 30)

    def test_no_test_label_leakage(self):
        rng = np.random.default_rng(27)
        test = np.arange(120) >= 80
        y = rng.normal(size=120)
        args = (test, rng.integers(18, 60, 120), self.sex,
                *[c + rng.normal(size=120) for c in (165, 75, 90)])
        errors = models(*args, y)
        changed = models(*args, y + test * 5)
        for key in errors:
            np.testing.assert_allclose(errors[key], changed[key] + 5)

    def test_design(self):
        female = self.sex == 1
        x = self.sex + np.tile([0, 1], 60)
        self.assertAlmostEqual(self.design.mean(x, female, np.full(120, 4.))['mean'], 1.5)
        diff = self.design.difference(x, female, ~female)
        np.testing.assert_allclose(diff['ci95'], [1, 1])
        with self.assertRaises(ValueError):
            self.design.difference(x, female, female)

    def test_regional(self):
        # Only the first 116 have height overlap.
        ones = np.ones(120)
        h = 171 * ones
        h[-4:] += 10 + self.sex[-4:] * 25
        regions = np.c_[20 + 6 * self.sex, 8 + 4 * self.sex, 9 + 2 * self.sex, 3 * ones]
        result = standardized(regions, 24 * ones, self.sex, h, 23 * ones,
                              .51 * h, self.design, True)
        self.assertEqual(result['n'], 116)
        self.assertAlmostEqual(result['legs']['mean'], 4)
        self.assertAlmostEqual(result['total']['mean'], 6)

    def test_denominators(self):
        a = json.loads((HERE/'results.json').read_text())
        for k in ('age', 'sex', 'race_and_hispanic_origin', 'age_by_sex',
                  'race_and_hispanic_origin_by_sex'):
            self.assertEqual(sum(s['retained'] for s in a[k].values()), 2426)
            self.assertEqual(sum(s['adult_dxa_records'] for s in a[k].values()), 3515)
        for s in a['regional'].values():
            self.assertAlmostEqual(sum(s[p]['mean'] for p in ('legs','trunk','arms_and_head')),
                                   s['total']['mean'], delta=.001)  # DXA masses are rounded


if __name__ == '__main__':
    unittest.main()
