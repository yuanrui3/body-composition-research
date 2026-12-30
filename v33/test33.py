"""Synthetic model and aggregate consistency checks. No external service or raw data."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for version in ('v30', 'v31', 'v32'):
    sys.path.insert(0, str(ROOT / version))
import model30
import model31
import model32
import model33
from metrics33 import holm, pvalue


class Release(unittest.TestCase):
    def test_synthetic(self):
        rng = np.random.default_rng(33)
        x = rng.normal(size=(30, 6))
        y = 20 + x[:, 0]
        beta, bias = model31.ridge(x, y, .004)
        self.assertTrue(np.isfinite(x @ beta + bias).all())
        self.assertIn('calibration', model30.MODES)
        self.assertAlmostEqual(model32.view_weight(64), .45)
        ratings = rng.integers(0, 4, size=(30, 6)).astype(float)
        ratings[:3, 1] = np.nan
        local = y + rng.normal(size=len(y))
        external = y + rng.normal(size=len(y))
        h = model33.fit(local, external, ratings, y, y < 19)
        p = model33.predict(h, local, external, ratings)
        self.assertTrue(np.all(abs(p - .7*local - .3*external) <= 4.00001))
        np.testing.assert_allclose(model33.predict(h, local, external, ratings*np.nan), local)
        with self.assertRaises(ValueError):
            model33.predict(h, local, external, ratings[:, :5])

    def test_aggregate(self):
        d = json.loads((ROOT / 'v33/results.json').read_text())
        tests = d['primary']
        self.assertEqual(len(tests), 9)
        np.testing.assert_allclose(holm([a['p'] for a in tests.values()]),
                                   [a['holm'] for a in tests.values()])
        self.assertAlmostEqual(pvalue(np.ones(7)), 2/128)
        for g, n in [('all', 93), ('lean_women', 8), ('lean_men', 7)]:
            one, four = [d['paired'][k][g] for k in ('1', '4')]
            self.assertEqual((one['n'], four['n']), (n, n))
            self.assertAlmostEqual(d['rerating'][g]['first'], four['v33']['mae'])
            for method in ('v31', 'v32', 'gemini'):
                comparison = tests[g + '_' + method]
                self.assertAlmostEqual(four['v33']['mae'] - four[method]['mae'],
                                       comparison['difference'])
                self.assertGreater(comparison['holm'], .05)
        self.assertEqual(d['single_all']['1']['all']['n'], 106)
        self.assertEqual(d['transfer']['4']['all']['n'], 63)


if __name__ == '__main__':
    unittest.main()
