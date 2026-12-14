"""Synthetic regression tests for frozen folds, common cohorts and range guards."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import fusion
import guard
import paired
from legacy5.core import oof


def cohort(n=80):
    rng = np.random.default_rng(43)
    data, rows = {}, {}
    for i in range(n):
        key = 'synthetic-person-%d' % i
        profile = rng.uniform(.4, .8, 6)
        data[key] = dict(fat=20 * profile[0] + 5 * (i % 2) + rng.normal(),
                         age=22 + i % 20, female=i % 2, h=160 + i % 30, w=60 + i % 21)
        rows[key] = dict(video=profile, photo=profile[::-1], v5=profile * 2,
                         v5_crop=profile + .2, vein_score=rng.random(),
                         muscle_score=rng.random(), face_ratio=rng.random())
    return data, rows


class PairedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data, rows = cohort()
        keys = sorted(data, key=lambda k: hashlib.sha256(('paired3/' + k).encode()).digest())
        # Removing cases at the start changes fold assignment if re-sorted after filtering.
        for k in keys[0:25:5]:
            rows[k]['video'] = None
        for k in keys[1:25:5]:
            del rows[k]['vein_score']
        for k in keys[2:25:5]:
            del rows[k]['v5']
        for k in keys[3:25:5]:
            del rows[k]['muscle_score']
        for k in keys[1::2]:
            del rows[k]['photo']
        rows['unmatched'] = dict(video=[1e6] * 6)
        cls.data, cls.rows, cls.keys = data, rows, keys
        cls.report, cls.weights = paired.study(data, rows)

    def test_export_new_profiles_only(self):
        w = self.weights
        self.assertEqual(w['schema'], 'torso-v6-1')
        self.assertTrue(w['research_only'])
        self.assertEqual(set(w['models']), {'photo', 'video', 'meta_photo', 'meta_video'})
        for name, model in w['models'].items():
            mode = name.split('_')[-1]
            self.assertEqual(model['kind'], mode)
            fields = list(fusion.META if name.startswith('meta_') else ()) + list(fusion.SHAPE)
            self.assertEqual(model['fields'], fields)
            self.assertEqual(len(model['coef']), 17 if name.startswith('meta_') else 6)
            self.assertEqual(model['cv']['n'], model['n'])
            self.assertLessEqual(max(model['high'][-6:]), .8)
            labels = [self.data[k]['fat'] for k in self.keys if self.rows[k].get(mode) is not None]
            self.assertEqual(model['reference_range'], [min(labels), max(labels)])
        self.assertEqual(self.report['face_ratio']['status'], 'unavailable')
        self.assertNotIn('synthetic-person-', json.dumps([self.report, w], allow_nan=False))

    def test_frozen_folds_and_refitted_baselines(self):
        self.assertEqual(self.report['coverage']['matched'], 80)
        self.assertEqual(self.report['models']['video']['folds'], [11, 16, 16, 16, 16])
        pairs = self.report['comparisons']
        self.assertEqual(pairs['video vs v5']['folds'], [11, 16, 11, 16, 16])
        self.assertAlmostEqual(pairs['video vs v5']['delta_mae']['mean'], 0)
        self.assertEqual(pairs['video+vein_score+muscle_score vs video']['n'], 65)
        result = pairs['video+vein_score vs video']
        subset = [(i % 5, k) for i, k in enumerate(self.keys)
                  if self.rows[k].get('video') is not None and 'vein_score' in self.rows[k]]
        folds, keys = zip(*subset)
        x = np.array([self.rows[k]['video'] for k in keys])
        y = np.array([self.data[k]['fat'] for k in keys])
        cue = np.array([self.rows[k]['vein_score'] for k in keys])
        # Compare to the independent v5 ridge implementation on exactly this subset.
        b = oof(x, y, np.array(folds)) - y
        a = oof(np.c_[x, cue], y, np.array(folds)) - y
        self.assertAlmostEqual(result['baseline_error']['mae'], abs(b).mean())
        self.assertAlmostEqual(result['candidate_error']['mae'], abs(a).mean())
        np.testing.assert_allclose(result['delta_mae']['ci95'], fusion.compare(a, b)['ci95'])

    def test_guard_reads_all_four_new_fits(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'weights.json'
            path.write_text(json.dumps(self.weights, allow_nan=False))
            for name, model in self.weights['models'].items():
                mode = model['kind']
                meta = [30, 1, 175, 70] if name.startswith('meta_') else None
                result = guard.infer([.6] * 6, mode, research=True, studio=True,
                                     metadata=meta, weights_path=path)
                self.assertEqual(result['status'], 'research_only', msg=result)
                self.assertEqual(list(result['outputs']), [name])
                self.assertEqual(result['outputs'][name]['study_n'], model['n'])

    def test_labels_of_held_out_people_do_not_change_prediction_or_support(self):
        x = np.full((50, 6), .5)
        x[0, 0] = 20  # one feature outside every training observation for this fold
        folds = np.arange(50) % 5
        y = np.arange(50.) + 1
        e, valid, counts = paired._held_out(x, y, folds)
        self.assertFalse(valid[0])
        self.assertEqual(counts['input_range'], 1)
        other = y.copy()
        other[folds == 0] = 99
        e2, valid2, _ = paired._held_out(x, other, folds)
        np.testing.assert_allclose((e + y)[::5], (e2 + other)[::5])
        np.testing.assert_array_equal(valid[::5], valid2[::5])

    def test_output_gate_counts_only_in_range_inputs(self):
        # Each elevated feature occurs in training, but never together.
        x, y = np.full((50, 6), .5), np.full(50, 10.)
        folds = np.arange(50) % 5
        for i in range(1, 49):
            if folds[i] != 0:
                x[i, i % 6] += .1
                y[i] = 20
        x[0] += .1
        e, valid, counts = paired._held_out(x, y, folds)
        self.assertGreater(e[0] + y[0], y.max())
        self.assertFalse(valid[0])
        self.assertEqual(counts, {'input_range': 0, 'output_range': 1})

    def test_group_threshold_and_coverage(self):
        photo = self.report['models']['photo']
        self.assertEqual(photo['n'], 40)
        self.assertEqual(photo['n'], photo['supported_n'] + sum(photo['support_rejections'].values()))
        for label, group in photo['by_recorded_sex'].items():
            self.assertEqual(group['matched'], 40)
            self.assertEqual('cv' in group, group['n'] >= 15)
            self.assertEqual('supported_cv' in group, group['supported_n'] >= 15)
        self.assertNotEqual(self.report['comparisons']['video vs photo']['status'], 'evaluated')

    def test_missing_inputs_and_invalid_rows(self):
        data, rows = cohort(39)
        self.assertEqual(paired.study(data, rows)[1]['models'], {})
        for bad in ([-1] * 6, [np.nan] * 6, [.5] * 7):
            next(iter(rows.values()))['video'] = bad
            with self.assertRaises(ValueError):
                paired.study(data, rows)


if __name__ == '__main__':
    unittest.main()
