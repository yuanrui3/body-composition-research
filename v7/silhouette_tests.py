"""Synthetic shape and aggregate checks. No private BodyM inputs required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import silhouette as s


def groups():
    out = []
    for i in range(50):
        v = .48 + i/200
        front = np.full((3, 24), v) + np.array([-.04, .01, .03])[:, None]
        side = np.array([.1, .13, .11, .14])+.45*v
        out.append((front, side))
    return out


class SilhouetteTests(unittest.TestCase):
    def test_center_connected_profile_and_cropping(self):
        m = np.zeros((960, 720), np.uint8)
        m[80:880, 300:420] = 255
        m[190:500, 450:475] = 255
        np.testing.assert_allclose(s.profile(m), .5)
        m[270:505, 420:450] = 255
        self.assertGreater(s.profile(m)[12], .65)
        m[300:355, :] = 0
        self.assertIsNone(s.profile(m))
        m[:] = 0
        m[:, 300:420] = 255
        self.assertIsNone(s.profile(m))

    def test_invalid_pixels_and_empty(self):
        m = np.zeros((960, 720), np.uint8)
        self.assertIsNone(s.profile(m))
        m[0, 0] = 128
        with self.assertRaises(ValueError):
            s.profile(m)
        with self.assertRaises(ValueError):
            s.profile(m.T)

    def test_repeated_views_do_not_boost_training_weight(self):
        values = groups()
        same = s.fit(values)
        front, side = values[-1]
        values[-1] = np.repeat(front, 11, axis=0), side
        repeated = s.fit(values)
        for key in ('center', 'scale', 'offset', 'coef'):
            np.testing.assert_allclose(repeated[key], same[key], atol=1e-10)

    def test_regularization_and_baselines(self):
        values = groups()
        penalized, ordinary = s.fit(values), s.fit(values, 0.)
        report = s.evaluate(values, penalized, ordinary)
        self.assertLess(report['pair_gap']['encoder'], report['pair_gap']['ridge'])
        self.assertLess(report['encoder_mae'], report['training_mean_mae'])
        self.assertEqual(report['pair_gap']['people'], len(values))

    def test_encoder_and_schema(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/'weights.json'
            fitted = s.fit(groups())
            path.write_text(json.dumps(fitted))
            model = s.load(path)
            x = np.full((5, 3, 24), .55)
            z = s.encode(model, x)
            self.assertEqual(z.shape, (5, 3, 4))
            np.testing.assert_allclose(s.encode(model, x[0, 0]), z[0, 0])
            for update in (dict(source='BodyM/testA'), dict(mask_only=False),
                           dict(coef=[[0]*24]*4), dict(center=[float('inf')]*24),
                           dict(scale=[0.]*24), dict(anchors=[.1, .4])):
                path.write_text(json.dumps(dict(fitted, **update)))
                with self.assertRaises(ValueError):
                    s.load(path)
            for invalid in (np.ones(23), [np.nan]*24, [0]*24, [False]*24, 1.):
                with self.assertRaises(ValueError):
                    s.encode(model, invalid)

    def test_installed_weights_and_separate_test_splits(self):
        report = json.loads(s.WEIGHTS.with_name('silhouette_study.json').read_text())
        model = s.load()
        self.assertEqual(report['train']['people'], model['people'])
        self.assertEqual(report['train']['front_masks'], model['front_masks'])
        for split, (pairs, n, _) in s.SPLITS.items():
            row = report[split]
            self.assertEqual(sum(row['pair_counts'].values()), pairs)
            self.assertLessEqual(row['people'], n)
            if split != 'train':
                self.assertLess(row['metrics']['encoder_minus_training_mean']['ci95'][1], 0)


if __name__ == '__main__':
    unittest.main()
