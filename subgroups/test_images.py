"""No private inputs required."""
import json
import unittest

import numpy as np

from subgroups import audit_images as audit


class Tests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(347)
        self.x = np.column_stack([rng.integers(18, 60, 80), np.arange(80) % 2,
                                  rng.uniform(.4, .6, size=(80, 2))])
        self.train, self.test = np.arange(60), np.arange(60, 80)

    def test_reference_and_age_validation(self):
        for field, value in [(0, 15), (1, 3), (0, np.nan), (2, 0), (3, -1)]:
            x = self.x.copy()
            x[4, field] = value
            with self.assertRaises(ValueError):
                audit.validate_meta(x)

    def test_cross_fit(self):
        residual = 2 + self.x[:, 0]/20 - self.x[:, 1]*3
        pred = np.ones((20, 2))
        p = audit.corrected(self.x, self.train, residual[self.train], self.test, pred)
        np.testing.assert_allclose(p['age_sex'], pred+residual[self.test, None])
        np.testing.assert_allclose(p['intercept'], pred+residual[self.train].mean())
        for test in (self.test-1, np.repeat(79, 20)):
            with self.assertRaises(ValueError):
                audit.corrected(self.x, self.train, residual[self.train], test, pred)

    def test_slopes(self):
        y = -3*self.x[:, 1] + 2*self.x[:, 0]/10
        slopes = audit.slopes(y, self.x)
        self.assertAlmostEqual(slopes['per_decade']['mean'], 2)
        self.assertAlmostEqual(slopes['female_minus_male']['mean'], -3)
        y += self.x[:, 1]*self.x[:, 0]/10
        self.assertAlmostEqual(audit.slopes(y, self.x, interaction=True)['female_minus_male_per_decade']['mean'], 1)

    def test_directions(self):
        signed, absolute = audit.losses(np.array([[10, 20], [14, 16]]), np.array([15, 12]))
        np.testing.assert_array_equal(signed, [0, 3])
        np.testing.assert_array_equal(absolute, [5, 3])

    def test_overlap(self):
        female = self.x[:, 1] == 1
        score = np.where(female, 31, 15)
        self.assertNotIn('bias_gap', audit.score_overlap(score, self.x[:, 1], female))
        score[:60] = 22
        out = audit.score_overlap(score, self.x[:, 1], female)
        self.assertEqual(out['female'], 30)
        self.assertEqual(out['male'], 30)
        self.assertEqual(out['bias_gap'], 1)

    def test_report(self):
        report = json.loads((audit.HERE/'results.json').read_text())
        for key, n, total in [('crop', 94, 106), ('full', 96, 106), ('UGS', 382, 396), ('FGS', 383, 396)]:
            study = report['studies'][key]
            groups = study['groups']
            for field, value in [('scored', n), ('eligible', total)]:
                self.assertEqual(groups['all'][field], value)
                self.assertEqual(sum(groups[g][field] for g in ('female', 'male')), value)
                self.assertEqual(sum(row[field] for k, row in groups.items() if '_' in k), value)
            contrasts = study['contrasts']
            self.assertAlmostEqual(contrasts['bias']['raw_gap']['mean'],
                                   contrasts['prediction_gap']['mean']-contrasts['bia_gap']['mean'])
            for arm in study['residual_experiments'].values():
                self.assertAlmostEqual(arm['mae']-groups['all']['mae']['mean'], arm['paired_mae_change']['mean'])


if __name__ == '__main__':
    unittest.main()
