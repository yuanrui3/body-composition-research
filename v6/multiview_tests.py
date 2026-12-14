"""Synthetic participant tests and checks against the anonymous aggregate reports."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import fusion
import multiview as mv
import multiview_study as study


class TrainingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(46)
        self.x = [rng.uniform(.7, 1.1, (1 + i % 8, 6)) for i in range(55)]
        self.y = np.array([12*g[:, 0].mean() + rng.uniform(3., 8.) for g in self.x])

    def test_equal_weight_per_person_and_order_independence(self):
        a = mv.fit(self.x, self.y)
        other = [np.tile(g[::-1], (1 + i % 3, 1)) for i, g in enumerate(self.x)]
        b = mv.fit(other, self.y)
        for key in ('center', 'scale', 'coef', 'intercept'):
            np.testing.assert_allclose(a[key], b[key], rtol=0, atol=1e-11)

    def test_zero_is_mean_fit_and_one_is_person_balanced_frame_fit(self):
        means = np.array([g.mean(0) for g in self.x])
        baseline = fusion.fit(means, self.y, [])
        np.testing.assert_allclose(mv.fit(self.x, self.y, 0)['coef'], baseline['coef'])
        z = np.vstack([(g-means.mean(0))/means.std(0)/np.sqrt(len(g)) for g in self.x])
        t = np.concatenate([np.full(len(g), (y-self.y.mean())/np.sqrt(len(g)))
                            for g, y in zip(self.x, self.y)])
        coef = np.linalg.solve(z.T @ z + .03*len(means)*np.eye(6), z.T @ t)
        np.testing.assert_allclose(mv.fit(self.x, self.y, 1)['coef'], coef)

    def test_variance_cost_and_no_people_double_counted(self):
        def variance(p):
            m = mv.fit(self.x, self.y, p)
            return np.mean([np.var(fusion.apply(m, g)) for g in self.x])
        self.assertLess(variance(2), variance(1))
        self.assertLess(variance(1), variance(0))
        with self.assertRaises(ValueError):
            study.study(['duplicate']*len(self.x), self.x, self.y)
        with self.assertRaises(ValueError):
            mv.fit(self.x, self.y, -1)
        for bad in ([[1.]*5], [[np.nan]*6], [['1']*6], [], [[0]*6]):
            with self.assertRaises(ValueError):
                mv.matrix(bad)

    def test_sample_subsets_and_average_loss_before_person_aggregation(self):
        self.assertEqual(len(study.subsets(8, 4, 0)), 70)
        ix = study.subsets(25, 6, 42)
        np.testing.assert_array_equal(ix, study.subsets(25, 6, 42))
        self.assertTrue(all(len(set(row)) == 6 for row in ix))
        model = dict(center=np.zeros(6), scale=np.ones(6), coef=np.ones(6), intercept=11.,
                     low=np.zeros(6), high=np.ones(6)*2, reference_range=[5, 30])
        scores, r = study.score_person(np.array([[1.]*6, [2.]*6]), 20.,
                                      dict.fromkeys(study.ARMS, model), 1)
        self.assertEqual(study.pair_gap(scores[:, 0]), 6.)
        self.assertEqual(r[1]['consistent'], 3.)
        self.assertEqual(r[2]['consistent'], 0.)
        self.assertEqual(r[2]['best_of_k'], 3.)

    def test_held_out_predictions_do_not_use_their_own_reference(self):
        ids = [f'example-{i}' for i in range(len(self.y))]
        with patch.object(study, 'fit_arms', wraps=study.fit_arms) as fit:
            r, ordered, targets = study.study(ids, self.x, self.y)
        self.assertEqual(fit.call_count, 5)
        for fold, call in enumerate(fit.call_args_list):
            training, labels = call.args
            train = np.arange(len(ids)) % 5 != fold
            np.testing.assert_array_equal(labels, targets[train])
            expected = [group for group, use in zip(ordered, train) if use]
            self.assertEqual(len(training), len(expected))
            for actual, original in zip(training, expected):
                np.testing.assert_array_equal(actual, original)
        other, _, _ = study.study(ids[::-1], self.x[::-1], self.y[::-1])
        self.assertEqual(r, other)
        self.assertEqual(r['folds'], [11]*5)
        self.assertNotIn('example-', json.dumps(r, allow_nan=False))
        for rec in r['fixed_cohort'].values():
            self.assertEqual(rec['n'], r['fixed_cohort']['1']['n'])


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.model = mv._load(mv.WEIGHTS)
        center = np.asarray(self.model['center'])
        delta = np.minimum(center-self.model['low'], self.model['high']-center)/10
        self.profiles = [center-delta, center+delta]

    def test_guards_and_no_outlier_masking(self):
        for flags in ({}, dict(studio=True), dict(research=True)):
            self.assertNotIn('outputs', mv.infer_album(self.profiles, **flags))
        def run(x):
            return mv.infer_album(x, studio=True, research=True)
        self.assertEqual(run(self.profiles), run(self.profiles[::-1]))
        self.assertEqual(run(self.profiles)['status'], 'research_only')
        self.assertEqual(run(self.profiles[:1])['reasons'], ['unsupported_album_size'])
        self.assertEqual(run(self.profiles*5)['reasons'], ['unsupported_album_size'])
        hi, low = self.model['high'], self.model['low']
        self.assertEqual(run([hi+.01, low-.01])['reasons'], ['outside_training_range'])
        self.assertEqual(run([[np.nan]*6]*2)['reasons'], ['invalid_profile'])

    def test_incompatible_evidence_and_missing_files(self):
        with TemporaryDirectory() as root:
            path = Path(root)/'weights.json'
            def run():
                return mv.infer_album(self.profiles, studio=True, research=True, weights_path=path)
            self.assertEqual(run()['reasons'], ['weights_unavailable'])
            raw = json.loads(mv.WEIGHTS.read_text())
            for change in (dict(schema='other'), dict(penalty=0), dict(research_only=False),
                           dict(validation={'2': dict(n=1, mae=1)}), dict(scale=[0.]*6)):
                path.write_text(json.dumps(dict(raw, **change)))
                self.assertEqual(run()['reasons'], ['incompatible_weights'])

    def test_published_counts_and_repeatability(self):
        r = json.loads((mv.WEIGHTS.parent/'multiview.json').read_text())
        self.assertEqual(r['participants'], 106)
        self.assertAlmostEqual(r['original_best_mae'], 3.728754, places=5)
        self.assertEqual(r['usable_views'], 922)
        for k, row in r['fixed_cohort'].items():
            self.assertEqual(row['n'], r['fixed_cohort']['1']['n'])
            self.assertAlmostEqual(row['vs_one']['delta_mae']['mean'],
                                   row['mae']['consistent']-r['fixed_cohort']['1']['mae']['consistent'])
        for k, cv in self.model['validation'].items():
            row = r['all_eligible'][k]
            self.assertEqual(cv['n'], r['coverage'][k])
            self.assertEqual(cv['mae'], row['mae']['consistent'])
            self.assertLess(row['vs_mean']['delta_mae']['ci95'][1], 0)
            self.assertGreaterEqual(row['support']['people'], fusion.MIN_N)
