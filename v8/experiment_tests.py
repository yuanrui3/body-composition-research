"""Synthetic adults only. Exercise the full nested fit using the frozen shape maps."""
import unittest

import numpy as np

import experiment
import metrics
import sets


def artificial_cohort():
    rng = np.random.default_rng(2608)
    size = rng.uniform(-1., 1., 90)
    targets = 23. + 4.*size + rng.normal(0., 2., len(size))
    rows = []
    for i, z in enumerate(size):
        frames = []
        for j in range(2+i % 4):
            frame = {}
            for key in ('full', 'crop'):
                # Some adults have no repeated crops. Some pairs and sets coincide.
                if key == 'crop' and i % 7 == 1 and j > 0:
                    continue
                t = .08*z + rng.normal(0., .012)
                frame[key] = dict(
                    primary=True, technical=float(rng.uniform(.65, .95)),
                    pose=rng.normal([.73, 0., 0., 0., 0.], [.03, .03, .02, .06, .05]),
                    portrait=np.linspace(.56, .77, 12)+t,
                    contour=np.linspace(.85, .68, 24)+t)
            frames.append(frame)
        rows.append(frames)
    return rows, targets


class NestedStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.y = artificial_cohort()
        cls.study = experiment.Study(cls.rows, cls.y)
        cls.test = cls.study.ids[cls.study.ids % 5 == 0]
        cls.train = cls.study.ids[cls.study.ids % 5 != 0]

    def test_outer_test_labels_do_not_change_models_or_predictions(self):
        changed = self.y.copy()
        changed[self.test] += 25.
        other = experiment.Study(self.rows, changed)
        fit = self.study.calibrated_fit(self.train, complete=True)
        alt = other.calibrated_fit(self.train, complete=True)
        np.testing.assert_equal(fit, alt)
        a = self.study.corrected(fit, self.test, pair_test=True)
        b = other.corrected(alt, self.test, pair_test=True)
        self.assertEqual({r['kind'] for r in a if r['eligible']}, set(sets.KINDS))
        self.assertTrue(any('pairs' in r for r in a))
        self.assertEqual(len({(r['i'], r['kind']) for r in a}), len(a))
        np.testing.assert_equal(a, b)

    def test_calibration_labels_change_only_interval_radii(self):
        proper, cal = experiment.split_interval(self.train, 0)
        self.assertEqual(len(cal), experiment.N_CAL)
        np.testing.assert_array_equal(np.sort(np.r_[proper, cal]), self.train)
        changed = self.y.copy()
        changed[cal] += 25.
        other = experiment.Study(self.rows, changed)
        fit = self.study.interval_fit(self.train, 0)
        alt = other.interval_fit(self.train, 0)
        np.testing.assert_equal(self.study.corrected(fit, self.test),
                                other.corrected(alt, self.test))
        for key in sets.KINDS:
            for method in ('constant', 'adaptive'):
                radius = fit['intervals'][key].pop(method)
                alternative = alt['intervals'][key].pop(method)
                self.assertGreater(alternative, radius)
        np.testing.assert_equal(fit, alt)

    def test_equal_person_then_framing_then_unique_set_weights(self):
        study = self.study
        expected = []
        for i in self.train:
            framings = []
            for key in sets.KINDS:
                ix = study.sessions.get((i, key))
                if ix is None:
                    continue
                pairs = sets.pair_indices(study.q[ix], study.pose[ix])
                groups = {tuple(ix), (ix[0], ix[-1])}
                groups.update((ix[j], ix[k]) for j, k in pairs)
                framings.append(np.mean([study.design(np.array(g))['joint']
                                          for g in groups], axis=0))
            self.assertAlmostEqual(study.mass[study.set_ids == i].sum(), len(framings))
            expected.append(np.mean(framings, axis=0))
        m = study.fit(self.train)['models']['joint']
        self.assertEqual(m['n'], len(self.train))
        np.testing.assert_allclose(m['center'], np.mean(expected, axis=0), atol=1e-12)


class AggregationTests(unittest.TestCase):
    def test_paired_loss_has_one_vote_per_adult(self):
        n = 45
        y = np.full(n, 20.)
        rows = []
        keys = ('v6', 'v6_cal', 'v7', 'anatomy', 'joint', 'joint_cal', 'v7_cal', 'selected',
                'joint_without_anatomy', 'uniform_set', 'quality_set', 'diverse_set',
                'training_mean', 'diverse', 'quality')
        for i in range(n):
            v = np.full(20, 21.) if i == 0 else np.array([17., 23.])
            scores = dict.fromkeys(keys, 20.)
            scores.update(v7=float(v.mean()), joint=17. if i == 1 else 20.)
            rows.append(dict(i=i, scores=scores, n=len(v), v7_views=v,
                             anatomy_views=np.full(len(v), 20.)))
        out = metrics.panel(rows, y)
        self.assertEqual(out['views'], 20+2*(n-1))
        self.assertAlmostEqual(out['models']['v7']['mae'], 1/n)
        self.assertAlmostEqual(out['models']['joint']['mae'], 3/n)
        delta = out['delta']['joint-v7']
        self.assertEqual((delta['better'], delta['worse']), (1, 1))
        self.assertAlmostEqual(delta['mean'], 2/n)
        single = metrics.singles(rows, y, matched=False)
        self.assertAlmostEqual(single['v7'], (1+3*(n-1))/n)
        self.assertAlmostEqual(single['anatomy_minus_v7']['mean'], -single['v7'])
        with self.assertRaises(ValueError):
            metrics.panel(rows+[rows[0]], y)

    def test_interval_evaluation_counts_eligible_adults_only(self):
        n = 45
        rows = [dict(i=i, eligible=i<n, scores=dict(joint_cal=22.), constant=2.,
                     adaptive=1. if i == 0 else 3.) for i in range(n+1)]
        out = metrics.intervals(rows, np.full(n+1, 20.), .90)
        self.assertEqual((out['n'], out['eligible_v7']), (n, n+1))
        self.assertEqual(out['constant']['covered'], n)
        self.assertEqual(out['adaptive']['covered'], n-1)
        self.assertAlmostEqual(out['adaptive']['mean_width'], (2+6*(n-1))/n)
        self.assertAlmostEqual(out['adaptive']['score'], (2+20+6*(n-1))/n)
        self.assertAlmostEqual(out['adaptive_minus_constant_score']['mean'],
                               out['adaptive']['score']-4.)


if __name__ == '__main__':
    unittest.main()
