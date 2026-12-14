"""Synthetic checks and aggregate-only regression tests for the v7 experiment."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import geometry
import hybrid
import run
import study
import media
import portrait
import silhouette
from anatomy_tests import scene


class Measurements(unittest.TestCase):
    def test_distinct_silhouette_and_anatomy(self):
        obs = scene()
        row = geometry.features([obs]*5)
        reference = portrait.design(portrait.consensus([portrait.assess(obs)]*5))
        np.testing.assert_allclose(row['portrait'], reference)
        np.testing.assert_allclose(row['contour'], np.ones(24))
        self.assertLess(max(row['portrait']), .65)
        self.assertEqual(hybrid.design(reference, row['contour'], silhouette.load()).shape, (16,))

    def test_missing_center_or_cut_edges(self):
        for col in (slice(0, media.MID-55), slice(media.MID+55, None), media.MID):
            obs = scene()
            obs['mask'][24:27, col] = -1
            self.assertIsNone(geometry.exterior(obs))
        self.assertIsNone(geometry.exterior(dict(mask=np.full((193, 257), 255))))

    def test_scale_outlier_rejects_silhouette(self):
        with patch.object(geometry, 'exterior', side_effect=[np.ones(24)]*4+[np.full(24, 1.2)]):
            row = geometry.features([scene()]*5)
        self.assertIsNotNone(row['portrait'])
        self.assertIsNone(row['contour'])
        self.assertEqual(row['reasons'], ['unstable_silhouette'])


class Evaluation(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(135)
        self.ids = np.repeat(np.arange(20), 4)
        self.kind = np.tile(['crop', 'full'], 40)
        self.x = rng.uniform(.4, 1., (80, 36))
        self.y = rng.uniform(12, 34, 20)

    def test_duplicate_all_views_of_one_person_has_no_extra_weight(self):
        a = hybrid.fit(self.x, self.y, self.ids, .03, .5)
        repeat = np.r_[np.arange(80), np.arange(4)]
        b = hybrid.fit(self.x[repeat], self.y, self.ids[repeat], .03, .5)
        for k in ('center', 'scale', 'intercept', 'coef'):
            np.testing.assert_allclose(a[k], b[k], atol=1e-10)

    def test_outer_labels_cannot_change_inner_tuning_or_held_out_predictions(self):
        h = hybrid.design(self.x[:, :12], self.x[:, 12:], silhouette.load())
        def predict(y):
            ok = np.ones(len(h), dtype=bool)
            features = dict(raw=self.x, v7=h)
            return study.cross_fit(features, y, self.ids, self.kind, ok, np.zeros(len(h)), ok)
        a, support, choices = predict(self.y)
        y = self.y.copy()
        y[1] += 30
        b, other, changed = predict(y)
        mask = self.ids % 5 == 1
        self.assertEqual(choices[1], changed[1])
        np.testing.assert_array_equal(support[mask], other[mask])
        for key in a:
            np.testing.assert_array_equal(a[key][mask], b[key][mask])

    def test_session_pair_and_single_equal_participant_weight(self):
        n = 45
        ids = np.r_[np.repeat(np.arange(n), 2), np.zeros(8, int), n]
        pred = np.full(len(ids), 20.)
        pred[ids == 0] += 10
        pred[ids == 1] += [-2., 2.]
        out = study.compare(np.ones(len(ids), bool), ids, np.full(n+1, 20.), {'v7': pred})
        self.assertEqual(out['n'], n)
        self.assertEqual(out['pairs'], (n-1)+45)
        r = out['models']['v7']
        self.assertAlmostEqual(r['gap'], 4/n)
        self.assertAlmostEqual(r['single_mae'], 12/n)
        self.assertAlmostEqual(r['pair_mae'], 10/n)
        self.assertAlmostEqual(r['session_mae'], 10/n)


class GuardChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model, encoder = hybrid.load()
        cls.models = portrait.load(portrait.WEIGHTS), model, encoder
        cls.row = dict(portrait=model['center'][:12].tolist(), contour=encoder['center'].tolist(),
                       reasons=[], passed_sizes=5, recovered=False, retry=None)

    def test_bound_weights_and_validation(self):
        report = json.loads((hybrid.HERE/'results'/'study.json').read_text())
        old, model, _ = self.models
        self.assertEqual(report['encoder_sha256'], hybrid.digest(silhouette.WEIGHTS))
        self.assertEqual(report['v6_training_views'], old['views'])
        self.assertEqual(report['v7_training_views'], model['views'])
        self.assertEqual(report['participants'], model['n'])
        self.assertFalse(report['field_validated'])
        paired = report['conditions']['crop']['common_support']
        self.assertEqual(sum(paired['folds']), model['validation']['n'])
        self.assertEqual(paired['models']['v7']['session_mae'], model['validation']['mae_pp'])
        for key in ('v6', 'anatomy', 'training_mean', 'raw', 'matched_anatomy'):
            delta = paired['models']['v7']['session_mae']-paired['models'][key]['session_mae']
            self.assertAlmostEqual(paired['v7_minus'][key]['session_mae']['mean'], delta)
        self.assertLess(paired['v7_minus']['training_mean']['single_mae']['ci95'][1], 0)

    def test_mismatched_weights_rejected(self):
        with TemporaryDirectory() as d:
            p = Path(d)/'altered.json'
            p.write_bytes(silhouette.WEIGHTS.read_bytes()+b' ')
            with self.assertRaises(ValueError):
                hybrid.load(encoder_path=p)
            for key, bad in [('training_mean_delta_upper', float('nan')),
                             ('single_training_mean_delta_upper', 0.)]:
                weights = json.loads(hybrid.WEIGHTS.read_text())
                weights['validation'][key] = bad
                p.write_text(json.dumps(weights))
                with self.assertRaises(ValueError):
                    hybrid.load(path=p)

    def test_no_fallback_or_extrapolation(self):
        score, pair = run.scores(self.row, self.models)
        self.assertEqual(score['status'], 'research_only')
        self.assertEqual(len(pair), 2)
        for row in (dict(self.row, recovered=True), dict(self.row, reasons=['multiple_people']),
                    dict(self.row, portrait=None), dict(self.row, contour=None),
                    dict(self.row, contour=[100.]*24), dict(self.row, portrait=[100.]*12)):
            result, pair = run.scores(row, self.models)
            self.assertEqual(result['status'], 'withheld')
            self.assertIsNone(result['v7_pct'])
            self.assertIsNone(pair)

    def test_optional_session_duplicate_veto_and_opt_in(self):
        with TemporaryDirectory() as d, patch.object(run, 'inspect', return_value=self.row):
            paths = [Path(d)/f'private{x}.png' for x in ('a', 'b', 'c')]
            for p, color in zip(paths, ['white','black','white']):
                Image.new('RGB', (90, 80), color=color).save(p)
            quality = run.analyze(paths[:2], pose=object())
            self.assertNotIn('_pct', json.dumps(quality))
            self.assertNotIn('private', json.dumps(quality))
            raw = run.analyze(paths[:2], pose=object(), research=True)
            self.assertNotIn('session', raw)
            trial = run.analyze(paths[:2], pose=object(), research=True, same_session=True)
            self.assertEqual(raw['inputs'], trial['inputs'])
            self.assertEqual(trial['session']['used_inputs'], [1, 2])
            duplicate = run.analyze(paths, pose=object(), research=True, same_session=True)
            self.assertEqual(duplicate['session']['reasons'], ['duplicate_input'])
            with patch.object(hybrid, 'load', side_effect=ValueError):
                broken = run.analyze(paths, pose=object(), research=True)
            self.assertEqual(broken['reasons'], ['model_not_supported'])

    def test_ambiguity_and_order(self):
        rows = [dict(reasons=[]), dict(reasons=[]), dict(reasons=['multiple_people'])]
        pairs = [(18.014, 17.1051), (16.0111, 19.004), None]
        self.assertEqual(run.session(rows, pairs)['reasons'], ['multiple_people'])
        rows[-1]['reasons'] = ['raised_arm']
        s = run.session(rows, pairs)
        self.assertEqual(s['used_inputs'], [1, 2])
        self.assertEqual(s['v7_spread_pp'], 1.899)
        self.assertEqual(s['v7_pct'], 18.05)
        reverse = run.session(rows[::-1], pairs[::-1])
        self.assertEqual(reverse['v7_pct'], s['v7_pct'])
        self.assertEqual(run.session(rows[1:], pairs[1:])['status'], 'withheld')



if __name__ == '__main__':
    unittest.main()
