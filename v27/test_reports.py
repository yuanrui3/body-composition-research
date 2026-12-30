"""Check published denominators, unit conventions and rounded changes offline."""
from pathlib import Path
import json
import unittest

report = json.loads(Path(__file__).with_name('results.json').read_text())


class StudyReport(unittest.TestCase):
    def test_cohorts(self):
        s = report['studio']
        n = s['shared_mae']['n']
        self.assertEqual(s['offered'], 106)
        self.assertEqual(s['supported']['v26'], n + s['supported']['lost'])
        self.assertEqual(s['supported']['v27'], n + s['additional_mae']['n'])
        self.assertEqual(s['v27']['full']['n'], s['supported']['v27'])
        self.assertEqual(s['lean_women_mae']['n'], 10)
        self.assertEqual(s['v27']['disjoint']['n'], 100)
        self.assertLessEqual(s['both_partial_views'], s['v27']['complement']['n'])
        self.assertLessEqual(s['v27']['complement']['n'], s['v27']['disjoint']['n'])
        self.assertTrue(0 <= s['band_coverage_pct'] <= 100)

    def test_changes(self):
        s = report['studio']
        def check(key, n, before, after):
            d = s['differences'][key]
            self.assertEqual(d['n'], n)
            self.assertAlmostEqual(d['change'], after - before, delta=.015)
            self.assertLessEqual(d['low'], d['change'])
            self.assertLessEqual(d['change'], d['high'])
        for key, field in [('mae', 'shared_mae'), ('gap', 'pair_gap')]:
            r = s[field]
            check(key, r['n'], r['v26'], r['v27'])
        v = s['v27']
        self.assertEqual(v['full']['n'], v['single']['n'])
        check('set_minus_first_mae', v['full']['n'], v['single']['mae'], v['full']['mae'])

    def test_input_checks(self):
        f = report['field']
        self.assertEqual(f['offered'], 299)
        self.assertEqual(f['combined'] + f['upper'], f['v27_candidates']['native'])
        self.assertLessEqual(f['common_evidence'], f['v27_candidates']['both'])
        for key in ('v26_inputs', 'v26_appearance', 'v27_candidates'):
            r = f[key]
            for size in ('native', 'resized'):
                self.assertTrue(0 <= r['both'] <= r[size] <= f['offered'])
        self.assertTrue(all(0 <= auc <= 1 for auc in f['source_auc'].values()))


if __name__ == '__main__':
    unittest.main()
