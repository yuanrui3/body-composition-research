"""Synthetic tests and consistency checks for the walking control. No subject data."""
from io import BytesIO
import json
import unittest

import numpy as np
from PIL import Image

if __package__:
    from . import walk_study as walk
else:
    import walk_study as walk


def legs(gap=20):
    image = np.zeros((210, 160), bool)
    image[5:125, 36:76] = True
    image[125:205, 36:48] = True
    image[125:205, 48+gap:58+gap] = True
    image[125:160, 125:127] = True
    return image


def jpeg(mask):
    buffer = BytesIO()
    Image.fromarray((mask*255).astype('uint8')).save(buffer, format='JPEG', quality=98)
    return buffer.getvalue()


class WalkTests(unittest.TestCase):
    def test_thigh_width_ignores_stride_gap_and_small_run(self):
        for gap in (5, 15, 42):
            mask = legs(gap)
            np.testing.assert_allclose(walk.lower(mask), .11)
            np.testing.assert_allclose(walk.gait.describe(mask), .2)
        merged = legs()
        merged[125:205] = False
        merged[125:205, 48:78] = True
        np.testing.assert_allclose(walk.lower(merged), .15)

    def test_still_choice_and_extra_screen(self):
        a = legs()
        b = legs()
        b[125:205, 20:36] = True
        c = legs()
        c[125:205] = False
        c[125:205, 46:47] = True
        clip = walk.measure([jpeg(x) for x in [a, b, c, a, a]])
        self.assertEqual(clip.legacy_n, 5)
        self.assertEqual(clip.good_n, 4)
        np.testing.assert_allclose(clip.still[6:], .19)
        np.testing.assert_allclose(clip.median[6:], .11)
        np.testing.assert_allclose(clip.old, .20)
        np.testing.assert_allclose(clip.timed[[0, 7], 6:], .11)
        np.testing.assert_allclose(clip.timed[[1, 2, 3], 6:], .19)
        short = walk.measure([jpeg(x) for x in [a, b, c]])
        self.assertIsNone(short.still)
        self.assertIsNone(short.median)

    def test_missing_or_duplicate_still_rejected(self):
        slots = {('UGS', c, d): walk.Clip(np.ones(6), np.ones(9), np.ones(9), bytes([j]), 8, 8)
                 for j, (c, d) in enumerate(walk.SLOTS)}
        self.assertTrue(walk.usable(slots, 'UGS'))
        self.assertFalse(walk.usable(slots, 'FGS'))
        slots['UGS', 'WoJ', '1'].still_digest = slots['UGS', 'WoJ', '2'].still_digest
        self.assertFalse(walk.usable(slots, 'UGS'))

    def test_region_and_direction_isolation(self):
        x = np.arange(36.).reshape(2, 2, 9)
        jacket = 100+x
        z = walk.designs(x, jacket)
        mean = x.mean(1, keepdims=True)
        np.testing.assert_array_equal(z['torso'], mean[:, :, :3])
        np.testing.assert_array_equal(z['torso_hip'], mean[:, :, :6])
        np.testing.assert_array_equal(z['torso_thigh'][:, :, 3:], mean[:, :, 6:])
        np.testing.assert_array_equal(z['both'], mean)
        for j in [0, 1]:
            np.testing.assert_array_equal(z['one_lower'][:, j, :3], mean[:, 0, :3])
            np.testing.assert_array_equal(z['one_lower'][:, j, 3:], x[:, j, 3:])
            np.testing.assert_array_equal(z['split'][:, j, :3], x[:, j, :3])
            np.testing.assert_array_equal(z['split'][:, j, 3:], x[:, 1-j, 3:])
            np.testing.assert_array_equal(z['jacket'][:, j], (x[:, j]+jacket[:, 1-j])/2)
        with self.assertRaises(ValueError):
            walk.designs(x[:, :1], jacket[:, :1])

    def test_holdouts_and_clothing(self):
        rng = np.random.default_rng(90)
        x = rng.normal(size=(80, 2, 9))
        y = rng.uniform(10, 40, 80)
        f = np.arange(80) % 5
        p = walk.predict(x, x, y, f)
        for j in [0, 1]:
            np.testing.assert_allclose(p['jacket'][:, j], p['both'][:, 0])
        q = walk.predict(x, x+10, y+10*(f == 0), f)
        for arm in p.keys()-{'jacket'}:
            np.testing.assert_allclose(p[arm][f == 0], q[arm][f == 0])

    def test_paired_group_interaction_and_direction_losses(self):
        groups = np.arange(80) % 2
        y = np.full(80, 20.)
        p = {k: np.column_stack([y+2, y-2]) for pair in walk.PAIRS for k in pair}
        p['both'] = y[:, None]+groups[:, None]
        out = walk.report(p, y, groups)
        self.assertEqual(out['all']['scores']['torso'], dict(mae=2, bias=0))
        self.assertEqual(out['women']['change']['both minus torso']['mean'], -2)
        self.assertEqual(out['men']['change']['both minus torso']['mean'], -1)
        self.assertEqual(out['women_minus_men_change']['both minus torso']['ci95'], [-1, -1])
        groups[0] = 1
        small = walk.report(p, y, groups)
        self.assertEqual(small['women'], dict(n=39))
        self.assertNotIn('women_minus_men_change', small)
        with self.assertRaises(ValueError):
            walk.report(p, y, groups+1)

    def test_timing_repetition_does_not_increase_sample(self):
        rng = np.random.default_rng(189)
        x = rng.normal(size=(80, 2, 9))
        sex = np.arange(80) % 2
        y = rng.uniform(10, 40, 80)
        fold = np.arange(80) % 5
        raw = walk.report(walk.predict(x, x, y, fold), y, sex)
        repeated = np.repeat(x[:, :, None, :], len(walk.TIMES), axis=2)
        test = walk.timing(repeated, y, fold, sex)
        for g in ['all', 'women', 'men']:
            ref = raw[g]['change']['both minus torso']
            np.testing.assert_allclose(test[g]['change']['ci95'], ref['ci95'])
            np.testing.assert_allclose(test[g]['change_by_time'], ref['mean'])
            self.assertEqual(test[g]['change']['helped'], ref['helped'])

    def test_separate_hip_validation_target(self):
        rng = np.random.default_rng(73)
        x = rng.normal(size=(80, 2, 9))
        h = 52 + 4*x[:, :, 4].mean(1)
        f = np.arange(80) % 5
        out = walk.hip_check(x, h, f, np.arange(80) % 2)
        self.assertLess(out['women']['change']['torso_hip minus torso']['mean'], -1.)
        with self.assertRaises(ValueError):
            walk.hip_check(x, -h, f, np.arange(80) % 2)

    def test_aggregate_evidence(self):
        report = json.loads((walk.HERE/'results.json').read_text())
        self.assertFalse(report['frozen_photo_model_evaluated'])
        self.assertTrue(report['historical_scores_reproduced'])
        self.assertLessEqual(report['qc']['v10_frames'], report['qc']['v9_frames'])
        for speed, s in report['by_speed'].items():
            self.assertEqual(s['eligible']['all'], 396)
            self.assertEqual(s['historical']['all'], {'UGS':382, 'FGS':383}[speed])
            self.assertLessEqual(s['paired']['all'], s['historical']['all'])
            self.assertEqual(sum(s['fold_sizes']), s['paired']['all'])
            for label in ['all', 'women', 'men']:
                check = s['timing_sensitivity'][label]
                self.assertAlmostEqual(check['change']['mean'], np.mean(check['change_by_time']))
                self.assertAlmostEqual(check['change']['mean'], check['both_mae']-check['torso_mae'])
            for trial in [s['still'], s['median']]:
                for label in ['all', 'women', 'men']:
                    panel = trial[label]
                    self.assertEqual(panel['n'], s['paired'][label])
                    for pair, change in panel['change'].items():
                        a, b = pair.split(' minus ')
                        self.assertAlmostEqual(change['mean'], panel['scores'][a]['mae']-panel['scores'][b]['mae'])
                        self.assertLessEqual(change['helped']+change['hurt'], panel['n'])
                for pair, change in trial['women_minus_men_change'].items():
                    self.assertAlmostEqual(change['mean'], trial['women']['change'][pair]['mean']
                                           - trial['men']['change'][pair]['mean'])


if __name__ == '__main__':
    unittest.main()
