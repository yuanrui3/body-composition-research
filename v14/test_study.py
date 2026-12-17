"""Model isolation, reporting and parity checks without local workbooks."""
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from v6.legacy5.core import oof
from . import evaluation as ev, models, study


def synthetic():
    r = np.random.default_rng(8)
    ids = np.arange(106)
    sex = ids % 2
    raw = np.c_[r.uniform(19, 60, 106), sex, r.uniform(150, 185, 106), r.uniform(54, 94, 106)]
    x = r.uniform(.3, .9, (106, 6))
    inputs = dict(canonical=x, binned=x+.01, front=r.uniform(.4, .8, (106, 9)))
    y = 12 + 8*sex + 17*x[:, 0] + r.normal(size=len(ids))
    front = {i: 25+4*sex[i]+r.normal() for i in ids[10:]}
    held = [({i: p for i, p in front.items() if i % 5 == f}, [5, 60]) for f in range(5)]
    inner = [{i: 22+3*sex[i]+r.normal() for i in ids if i % 5 != f} for f in range(5)]
    return SimpleNamespace(y=y, sex=sex, front=front, held=held, inner=inner), raw, inputs


class Study(TestCase):
    def setUp(self):
        self.base, self.raw, self.inputs = synthetic()
        self.x = models.design(self.raw)
        self.y = self.base.y
        self.s = self.inputs['canonical']

    def test_design(self):
        from v6 import fusion
        expected = [fusion.design(dict(zip(fusion.META, row)), list(fusion.META)) for row in self.raw]
        np.testing.assert_allclose(self.x, expected)
        self.assertEqual(len(models.COLUMNS['v14']), 17)
        for i, v in [(0, 17), (1, 2), (2, np.nan), (3, 0)]:
            invalid = self.raw.copy()
            invalid[0, i] = v
            with self.assertRaises(ValueError):
                models.design(invalid)
        with self.assertRaises(ValueError):
            models.design(np.c_[self.raw, self.y])

    def test_records_join_guard(self):
        rows = {str(i): dict(fat=15, female=1, age=35, h=161, w=63, fatkg=14)
                for i in range(106)}
        y, sex = np.full(106, 15.), np.ones(106)
        with patch.object(study.ev.trial10.capture.studio, 'cohort', return_value=rows):
            a = study.aligned_records(None, y, sex)
            rows['1']['fatkg'] = 900
            np.testing.assert_array_equal(a, study.aligned_records(None, y, sex))
            for wrong_y, wrong_sex in [(y+1, sex), (y, 1-sex)]:
                with self.assertRaises(ValueError):
                    study.aligned_records(None, wrong_y, wrong_sex)

    def test_legacy_ridge_and_test_label_isolation(self):
        folds = np.arange(len(self.y)) % 5
        test = folds == 0
        for x in (self.x, np.c_[self.x, self.s]):
            p, flags = ev.crossfit(x, self.y)
            np.testing.assert_allclose(p, oof(x, self.y, folds), atol=1e-11)
            yy = self.y.copy()
            yy[test] += 15
            q, ok = ev.crossfit(x, yy)
            np.testing.assert_array_equal(p[test], q[test])
            np.testing.assert_array_equal(flags[test], ok[test])
            varied = x.copy()
            varied[0, 1] = 1000
            z, supported = ev.crossfit(varied, self.y)
            self.assertFalse(supported[0])
            np.testing.assert_array_equal(z[5::5], p[5::5])

    def test_nested_v10_training_only(self):
        first, counts = ev.stacked(self.base, self.x, self.s)
        self.assertEqual(counts, [84, 85, 85, 85, 85])
        test = list(self.base.held[0][0])
        # Alter global v10 predictions outside fold 0. Its trained stack must be unchanged.
        for f in range(1, 5):
            for i in self.base.held[f][0]:
                self.base.front[i] += 10
                self.base.held[f][0][i] += 10
        self.base.y[test] += 10
        second, _ = ev.stacked(self.base, self.x, self.s)
        for k, v in first.items():
            np.testing.assert_array_equal(v[test], second[k][test])
        self.base.inner[0][test[0]] = 40
        with self.assertRaises(ValueError):
            ev.stacked(self.base, self.x, self.s)

    def test_corrupt_support_rejected(self):
        del self.base.front[11]
        with self.assertRaises(ValueError):
            ev.stacked(self.base, self.x, self.s)

    def test_sign_and_match(self):
        d, _, mask = ev.evaluate(self.base, self.raw, self.inputs)
        self.assertEqual(mask.sum(), 96)
        self.assertEqual(d['matched']['women']['n'], 48)
        self.assertEqual(d['full']['women']['n'], 53)
        self.assertTrue(d['primary_passed'])
        self.assertLess(d['full']['all']['change']['v14_minus_records']['mean'], 0)
        self.assertEqual(d['guarded']['all']['n'], d['coverage']['common']['all'])
        self.raw[:, 1] = 1-self.raw[:, 1]
        with self.assertRaises(ValueError):
            ev.evaluate(self.base, self.raw, self.inputs)

    def test_missing_prediction_and_count_suppression(self):
        use = np.arange(len(self.y)) < 27
        p = self.y.copy()
        a = ev.summarize(self.y, self.base.sex, use, {'demo': p}, [])
        self.assertEqual(a['women'], dict(n=13, total=53))
        self.assertEqual(a['all']['scores']['demo']['mae'], 0)
        p[0] = np.nan
        with self.assertRaises(ValueError):
            ev.summarize(self.y, self.base.sex, use, {'demo': p}, [])

    def test_saved_aggregates(self):
        d = json.loads((study.OUT/'study.json').read_text())
        study.verify_records(d)
        self.assertEqual(d['frames'], 3476)
        self.assertEqual(d['coverage']['v10'], dict(all=96, women=49, men=47))
        for k in ('matched', 'full', 'stacked_same_train', 'guarded', 'controls'):
            for group, _ in ev.stats.GROUPS:
                row = d[k][group]
                for contrast, change in row['change'].items():
                    a, b = contrast.split('_minus_')
                    self.assertAlmostEqual(change['mean'], row['scores'][a]['mae']-row['scores'][b]['mae'])
                    self.assertEqual(sum(change[t] for t in ('helped', 'hurt', 'unchanged')), row['n'])
        self.assertEqual(d['primary_passed'], all(d['matched']['women']['change'][k]['ci95'][1] < 0
                                                for k in d['contrasts']))


class SplitAudit(TestCase):
    def test_hash_assignment_and_isolation(self):
        from . import followup
        from v6.legacy5.core import oof
        keys = [f'demo{i}' for i in range(106)]
        groups = followup.hashed(keys, 45)
        check = followup.hashed(keys[::-1], 45)
        np.testing.assert_array_equal(groups, check[::-1])
        np.testing.assert_array_equal(np.bincount(groups), [22, 21, 21, 21, 21])
        a, raw, _ = synthetic()
        x = models.design(raw)
        np.testing.assert_allclose(followup.losses(x, a.y, groups), abs(oof(x, a.y, groups)-a.y))
        with self.assertRaises(ValueError):
            followup.losses(x, a.y, np.zeros(len(x)))

    def test_repeats_average_within_adult(self):
        from . import followup
        sex = np.arange(50) % 2
        first, second = dict(v14=-3*sex), dict(v14=2*sex)
        d = followup.report(first, second, [first, second]*7, sex)
        self.assertEqual(d['women']['v14']['repeated']['helped'], 25)
        self.assertEqual(d['women']['v14']['improved'], 7)
        self.assertEqual(d['women_minus_men']['v14']['repeated']['mean'], -.5)
        self.assertEqual(d['all']['v14']['repeated']['mean'], -.25)

    def test_saved_replay(self):
        a = json.loads((study.OUT/'followup.json').read_text())
        b = json.loads((study.OUT/'study.json').read_text())
        self.assertTrue(a['full_reproduced'])
        self.assertEqual(a['initial_repeats_reproduced'], b['stability']['repeats'])
        for g, _ in ev.stats.GROUPS:
            x = a['full'][g]['v14']
            self.assertAlmostEqual(x['original'], b['full'][g]['change']['v14_minus_records']['mean'])
            self.assertLessEqual(x['improved'], a['repeats'])
            for k in ['leave_one_out', 'repeated']:
                self.assertEqual(sum(x[k][f] for f in ['helped','hurt','unchanged']), a['full'][g]['n'])
