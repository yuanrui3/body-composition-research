"""Synthetic checks for repeat participant splits. No private data needed."""
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from v14 import stability


class Stability(TestCase):
    def setUp(self):
        rng = np.random.default_rng(33)
        self.sex = np.arange(61) % 2
        self.records = np.column_stack((self.sex, rng.normal(size=(61, 3))))
        self.shape = rng.normal(size=(61, 6))
        self.y = 28. + 5. * self.shape[:, 0]
        self.support = np.arange(61) >= 6

    def report(self):
        return stability.run(self.records, self.shape, self.y, self.sex, self.support)

    def test_shared_assignments_and_reproducibility(self):
        with patch.object(stability, 'oof', wraps=stability.oof) as fit:
            report = self.report()
        self.assertEqual(report['repeats'], 50)
        self.assertEqual(fit.call_count, 100)
        assignments = set()
        for first, second in zip(fit.call_args_list[::2], fit.call_args_list[1::2]):
            folds = first.args[2]
            np.testing.assert_array_equal(folds, second.args[2])
            self.assertEqual(np.bincount(folds).tolist(), [13, 12, 12, 12, 12])
            self.assertEqual(first.kwargs['alpha'], .03)
            self.assertEqual(second.kwargs['alpha'], .03)
            assignments.add(tuple(folds))
        self.assertEqual(len(assignments), 50)
        self.assertEqual(report['matched']['all']['n'], 55)
        self.assertEqual(report['full']['all']['n'], 61)
        self.assertEqual(report['matched']['women']['fraction_improved'], 1.)
        self.assertLess(report['full']['men']['p95'], 0.)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), self.report())
        self.support[:] = True
        again = self.report()
        self.assertEqual(again['matched'], report['full'])

    def test_constant_features_and_small_cells(self):
        self.shape[:] = 1.
        self.support[:] = self.sex == 0
        report = self.report()
        self.assertEqual(report['matched']['women'], dict(n=0))
        self.assertAlmostEqual(report['full']['all']['mean'], 0.)
        self.assertEqual(report['full']['women']['improved'], 0)

    def test_invalid_rows_are_rejected(self):
        for change in (dict(shape=self.shape[:, :5]), dict(supported=self.support.astype(int)),
                       dict(y=self.y[:-1]), dict(records=self.records[1:]),
                       dict(sex=self.sex + 1), dict(y=np.full_like(self.y, np.nan))):
            inputs = dict(records=self.records, shape=self.shape, y=self.y,
                          sex=self.sex, supported=self.support)
            with self.assertRaises(ValueError):
                stability.run(**{**inputs, **change})

    def test_refit_resampling_keeps_fold_and_sex(self):
        ranks = stability.resample_adults(self.sex, np.random.default_rng(1))
        np.testing.assert_array_equal(ranks % 5, np.arange(len(ranks)) % 5)
        np.testing.assert_array_equal(self.sex[ranks], self.sex)
        self.assertLess(len(np.unique(ranks)), len(ranks))
        report = stability.refits(self.records, self.shape, self.y, self.sex, self.support, repeats=25)
        self.assertEqual(report['matched']['women']['draws'], 25)
        self.assertLess(report['full']['all']['percentiles_2_5_50_97_5'][2], 0.)
