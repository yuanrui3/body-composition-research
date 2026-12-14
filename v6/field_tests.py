"""Synthetic inputs and aggregate evidence only."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import field
import field_metrics
import guard
import media
import predict


def simulated(value):
    good = not isinstance(value, str)
    v = dict(metrics={}, accepted=good, warnings=[], reasons=[] if good else [value])
    if good:
        v['widths'] = [value] * 6
    return v


class PhotoTests(unittest.TestCase):
    def check_sizes(self, *values):
        with patch.object(media, 'observe', return_value={}), \
                patch.object(field.anatomy, 'assess', side_effect=list(map(simulated, values))):
            return field.assess(np.zeros((320, 240, 3), np.uint8), object(), details=True)

    def test_retry_boundary_only(self):
        r = self.check_sizes('unresolved_boundary', .91, .90, .92, 'unstable_outline')
        self.assertTrue(r['accepted'])
        self.assertEqual(r['passed_sizes'], 3)
        self.assertEqual(r['widths'], [.91]*6)
        self.assertEqual([d['percent'] for d in r['sizes']], list(field.SCALES))
        for issue in ('cropped_torso', 'arm_crossing', 'not_frontal', 'no_pose'):
            r = self.check_sizes(issue, .91, .90, .92, .93)
            self.assertFalse(r['accepted'])
            self.assertIn(issue, r['reasons'])
            self.assertNotIn('widths', r)

    def test_ambiguity_disagreement_and_low_support(self):
        cases = [('multiple_people', [.9]*4 + ['multiple_people']),
                 ('scale_disagreement', [.9]*4 + [1.1]),
                 ('few_stable_scales', [.9]*2 + ['no_pose']*3)]
        for issue, values in cases:
            r = self.check_sizes(*values)
            self.assertIn(issue, r['reasons'])
            self.assertFalse(r['accepted'])
            self.assertNotIn('widths', r)

    def test_field_never_scores_even_if_format_and_metadata_match(self):
        with tempfile.TemporaryDirectory() as root, \
                patch.object(field, 'assess', return_value=simulated(.99)), \
                patch.object(guard, 'infer', side_effect=AssertionError):
            photo = Path(root)/'private.png'
            Image.new('RGB', (960, 540)).save(photo)
            for studio in (True, False):
                r = predict.analyze(photo, studio=studio, field_photo=True, research=True,
                                    pose=object(), metadata=[28, 1, 170, 70])
                self.assertEqual(r['status'], 'withheld')
                self.assertNotIn('outputs', r)
                self.assertNotIn('private', json.dumps(r))
            movie = photo.with_suffix('.mp4')
            movie.touch()
            self.assertEqual(predict.analyze(movie, field_photo=True)['status'], 'withheld')


class StudyTests(unittest.TestCase):
    def test_frozen_folds_missing_rows_and_matched_controls(self):
        ids = sorted(['subject-%s' % i for i in range(65)],
                     key=lambda k: hashlib.sha256(('paired3/'+k).encode()).digest())
        x = np.random.default_rng(6).uniform(.7, 1.1, (65, 6)).tolist()
        y = [15 + 10*p[0] for p in x]
        shifted = x.copy()
        shifted[0:20:5] = [None]*4
        r = field_metrics.evaluate(ids, y, shifted, single=x, original=x)
        self.assertEqual(r['folds'], [9, 13, 13, 13, 13])
        self.assertAlmostEqual(r['frozen_studio']['mean_absolute_prediction_change'], 0)
        self.assertAlmostEqual(r['refit_vs_single']['delta_mae']['mean'], 0)
        self.assertEqual(r['cv']['n'], 61)
        self.assertEqual(r['supported_n'] + sum(r['support_rejections'].values()), 61)
        self.assertNotIn('subject-', json.dumps(r))
        self.assertEqual(r, field_metrics.evaluate(ids[::-1], y[::-1], shifted[::-1],
                                                   single=x[::-1], original=x[::-1]))

    def test_reject_invalid_or_insufficient_cohorts(self):
        x = [[1.]*6] * 40
        ids = list(map(str, range(40)))
        y = [20.]*40
        for people, values, profiles in [(['a']*40, y, x), (ids, [0.]*40, x),
                                         (ids, y, x[:-1]), (ids, y, [[1.]*5]*40)]:
            with self.assertRaises(ValueError):
                field_metrics.evaluate(people, values, profiles)
        r = field_metrics.evaluate(ids, y, [None]+x[1:])
        self.assertEqual(r['status'], 'insufficient_coverage')
        self.assertNotIn('cv', r)

    def test_external_studio_model_never_refitted(self):
        center = json.loads(guard.WEIGHTS.read_text())['models']['photo']['center']
        x = [center]*44 + [[4.]*6, None]
        with patch.object(field_metrics.fusion, 'fit', side_effect=AssertionError):
            a, b = [field_metrics.external_baseline([t]*46, x) for t in (15., 25.)]
        self.assertEqual(a['usable'], 45)
        self.assertEqual(a['within_range_n'], 44)
        self.assertAlmostEqual(a['within_range']['bias']['mean'] - b['within_range']['bias']['mean'], 10.)

    def test_aggregate_evidence_balances(self):
        report = json.loads((Path(__file__).parent/'results'/'field_study.json').read_text())
        self.assertEqual(report['scales_percent'], list(field.SCALES))
        self.assertEqual(report['conditions']['cut_hips_control']['usable'], 0)
        self.assertEqual(report['baseline']['usable'], 106)
        for r in report['conditions'].values():
            self.assertEqual(r['total'], 106)
            self.assertEqual(r['usable'], sum(r['folds']))
            self.assertEqual(r['single_n'] + r['recovered'] - r['lost'], r['usable'])
            if 'cv' in r:
                self.assertEqual(r['usable'], r['cv']['n'])
                for k in ('single_size_shift', 'refit_vs_single', 'frozen_studio'):
                    if k in r:
                        d = r[k]
                        self.assertAlmostEqual(d['mae']-d['baseline_mae'], d['delta_mae']['mean'])
