"""Offline tests. Only the aggregate replay check requires a saved report."""
import json
from pathlib import Path
import unittest

import numpy as np

if __package__:
    from .profile_extract import gait, measure, orientation
    from .transfer import Cohort, adjust, by_group, frozen, report, target_panel, within
else:
    from profile_extract import gait, measure, orientation
    from transfer import Cohort, adjust, by_group, frozen, report, target_panel, within


class SyntheticPose:
    """Generate upright landmarks and a full synthetic rectangular foreground."""
    class Detector:
        ambiguous = False

    det = Detector()

    def __init__(self):
        self.points = np.ones((33, 4))
        self.points[:, :2] = [100, 205]
        self.points[[11, 12], 1] = 100
        self.points[[23, 24], 1] = 220
        self.points[[27, 28], 1] = 389
        self.prob = np.zeros((450, 200))
        self.prob[20:420, 75:125] = 1

    def infer(self, _):
        return self.points, self.prob, .9, .95


class ProfileTest(unittest.TestCase):
    def test_orientation(self):
        self.assertEqual(orientation(.23, -.10), 'side')
        self.assertEqual(orientation(-.23, .10), 'side')
        self.assertEqual(orientation(.23, .25), 'other_view')
        self.assertEqual(orientation(.59, .34), 'front')
        self.assertEqual(orientation(-.59, -.34), 'other_view')

    def test_identical_mask_features(self):
        p = SyntheticPose()
        frame = np.zeros((*p.prob.shape, 3), np.uint8)
        side, x = measure(frame, p)
        self.assertEqual(side, 'side')
        np.testing.assert_allclose(x, np.full(6, 50/400))
        np.testing.assert_array_equal(x, gait.describe(p.prob > .5))
        p.points[15, 1] = 5
        self.assertEqual(measure(frame, p), ('height_check', None))

    def test_cropped_body(self):
        p = SyntheticPose()
        frame = np.zeros((*p.prob.shape, 3), np.uint8)
        p.prob[420:, 75:125] = 1
        self.assertEqual(measure(frame, p), ('mask_check', None))

    def test_ambiguous(self):
        p = SyntheticPose()
        p.det = SyntheticPose.Detector()
        p.det.ambiguous = True
        self.assertEqual(measure(None, p), ('multiple_people', None))


class TransportTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(45)
        self.x = rng.uniform(.10, .16, (80, 6))
        self.y = 21 + (self.x[:, 4]-.12)*100 + rng.normal(0, .5, 80)
        self.fold = np.arange(len(self.y)) % 5
        self.sample = Cohort(self.x, self.y, np.arange(80) % 2 == 0, self.fold)

    def test_fixed_center_and_extrapolation(self):
        x = self.x[3:6].copy()
        old, _ = frozen(self.sample, x)
        x[1, 4] = 1.
        new, support = frozen(self.sample, x)
        self.assertFalse(support['torso_hip'][1])
        self.assertTrue(support['torso'][1])
        np.testing.assert_array_equal(new['torso'], old['torso'])
        self.assertEqual(new['torso_hip'][0], old['torso_hip'][0])
        self.assertEqual(new['studio_mean'][1], self.y.mean())
        self.assertGreater(new['torso_hip'][1], self.y.max())

    def test_full_fold_exclusion(self):
        a = within(self.sample)
        hold = self.fold == 3
        self.sample.y[hold] += 10
        b = within(self.sample)
        for k in a:
            np.testing.assert_array_equal(a[k][hold], b[k][hold])
        self.assertAlmostEqual(b['local_mean'][hold][0], self.y[~hold].mean())

    def test_offset_excludes_test_fold(self):
        x = np.linspace(20., 40., len(self.y))
        centered, calibrated = adjust(x, 19., self.sample)
        hold = self.fold == 1
        self.sample.y[hold] += 2
        changed, updated = adjust(x, 19., self.sample)
        np.testing.assert_array_equal(changed, centered)
        np.testing.assert_array_equal(updated[hold], calibrated[hold])
        np.testing.assert_allclose(updated[~hold]-calibrated[~hold], .5)

    def test_report_equal_person_weight_and_bias(self):
        stats = by_group(self.sample, {'torso':self.y+3, 'torso_hip':self.y-1})
        self.assertEqual(stats['all']['n'], 80)
        self.assertEqual(stats['women']['n'], 40)
        self.assertEqual(stats['women']['scores']['torso_hip']['bias'], -1.)
        self.assertEqual(stats['all']['change']['torso_hip minus torso']['mean'], -2.)
        self.assertEqual(report(self.y[:3], {'torso':self.y[:3]}), {'n':3})

    def test_validation(self):
        bad = self.x.copy()
        bad[0, 2] = np.nan
        with self.assertRaises(ValueError):
            frozen(self.sample, bad)
        with self.assertRaises(ValueError):
            Cohort(self.x, self.y, self.sample.women, self.fold % 4)
        with self.assertRaises(ValueError):
            report(self.y, {'bad': self.y[:, None]})

    def test_jacket_does_not_select_primary_people(self):
        labels = {str(k): 20 for k in range(396)}
        sex = {k: int(k) % 2 for k in labels}
        clips = {k: {('UGS', c, d): np.full(6, float(d)/10) for c in ('WoJ','WJ')
                     for d in ('1', '2')} for k in labels}
        del clips['0']['UGS', 'WJ', '1']
        del clips['1']['UGS', 'WoJ', '1']
        cohort, paired, jacket, offered = target_panel(labels, clips, sex, 'UGS')
        self.assertEqual(offered['all'], 396)
        self.assertEqual(len(cohort.x), 395)
        self.assertEqual(paired.sum(), 394)
        self.assertEqual(jacket.shape, (394, 6))
        np.testing.assert_allclose(cohort.x, .15)


class AggregateTests(unittest.TestCase):
    def test_saved_counts(self):
        path = Path(__file__).with_name('results.json')
        if not path.exists():
            self.skipTest('Run the local study to check aggregates')
        data = json.loads(path.read_text())
        self.assertEqual(sum(data['studio']['qc'].values()), 3476)
        self.assertEqual(data['studio']['coverage']['offered']['all'], 106)
        self.assertEqual(data['walking']['qc']['accepted_frames'], 60926)
        for speed, matched in [('UGS', 382), ('FGS', 383)]:
            row = data['walking'][speed]
            self.assertEqual(row['retained']['all'], 396)
            self.assertEqual(row['sensitivity']['clothing']['n'], matched)
            shift = row['cohort_shift']
            for model, delta in shift['prediction_shift_pp'].items():
                self.assertAlmostEqual(delta-shift['reference_shift_pp'],
                                       row['all_profiles']['all']['scores'][model]['bias'])
            for label in ('all', 'women', 'men'):
                panel = row['all_profiles'][label]
                self.assertEqual(panel['n'], row['retained'][label])
                self.assertLessEqual(row['common_support'][label]['n'], row['within_source_ranges']['torso'][label])
                for key, values in panel['change'].items():
                    a, b = key.split(' minus ')
                    self.assertAlmostEqual(values['mean'], panel['scores'][a]['mae']-panel['scores'][b]['mae'])


if __name__ == '__main__':
    unittest.main()
