"""Consistency checks for the installed aggregate evidence and model files."""
import hashlib
import json
from pathlib import Path
import unittest

import fusion
import guard
import tables

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'


class ResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = json.loads((OUT/'evidence.json').read_text())

    def test_extractors_and_evidence(self):
        for key, digest in self.study['implementation']['sha256'].items():
            self.assertEqual(hashlib.sha256((ROOT/key).read_bytes()).hexdigest(), digest, key)
        self.assertEqual((OUT/'tables.md').read_text(), tables.render(self.study))
        self.assertEqual(self.study['coverage']['folds'], [22, 21, 21, 21, 21])
        self.assertEqual(self.study['video_coverage']['all']['clips'], 120)
        self.assertEqual(self.study['face_ratio']['n'], 0)

    def test_all_four_models_load_with_matching_held_out_errors(self):
        self.assertEqual(set(json.loads(guard.WEIGHTS.read_text())['models']), guard.MODELS)
        for name in guard.MODELS:
            meta = name.startswith('meta_')
            fields = list((fusion.META if meta else ()) + fusion.SHAPE)
            fitted = guard._load(guard.WEIGHTS, name, fields, 17 if meta else 6)
            study = self.study['models'][name]
            self.assertEqual(fitted['cv'], study['cv'])
            self.assertEqual(fitted['n'], sum(study['folds']))
            self.assertEqual(fitted['n'], study['supported_n'] + sum(study['support_rejections'].values()))
            self.assertEqual(fitted['n'], sum(row['n'] for row in study['by_recorded_sex'].values()))
            case = 'videos' if fitted['kind'] == 'video' else 'selected'
            self.assertEqual(fitted['n'], self.study['video_coverage']['matched'][case])

    def test_paired_denominators(self):
        for rec in self.study['comparisons'].values():
            self.assertEqual(rec['status'], 'evaluated')
            self.assertEqual(rec['n'], sum(rec['folds']))
            for subset in (rec, rec['supported_common']):
                self.assertLessEqual(subset['n'], rec['n'])
                candidate, baseline = subset['candidate_error'], subset['baseline_error']
                self.assertEqual(candidate['n'], subset['n'])
                self.assertEqual(baseline['n'], subset['n'])
                self.assertAlmostEqual(candidate['mae'] - baseline['mae'], subset['delta_mae']['mean'])



if __name__ == '__main__':
    unittest.main()
