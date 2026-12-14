"""Synthetic controls and integrity checks for the independent gait experiment."""
import json
import unittest

import numpy as np

import gait_control as gait


class GaitControlTests(unittest.TestCase):
    def test_mask_uses_widest_connected_run_and_rejects_truncation(self):
        mask = np.zeros((210,130), dtype=bool)
        mask[5:205,30:70] = True
        mask[30:140,80:95] = True
        np.testing.assert_allclose(gait.describe(mask), np.full(6,.20))
        mask[120,0] = True
        self.assertIsNone(gait.describe(mask))
        mask[120,:] = False
        self.assertIsNone(gait.describe(mask))

    def test_group_assignment_independent_of_input_order(self):
        keys = [str(i) for i in range(41)]
        group = gait.folds(keys)
        np.testing.assert_array_equal(group, gait.folds(keys[::-1])[::-1])
        with self.assertRaises(ValueError):
            gait.folds(keys+keys[:1])

    def test_complement_excludes_missing_widths(self):
        x = np.arange(24.).reshape(2,2,6)
        donor = 100 + x
        z = gait.profiles(x,donor)
        for j in (0,1):
            y = z['upper_plus_opposite_lower'][:,j]
            np.testing.assert_equal(y[:,:3],x[:,j,:3])
            np.testing.assert_equal(y[:,3:],donor[:,1-j,3:])
            both = z['complete_plus_opposite_lower'][:,j]
            np.testing.assert_equal(both[:,3:],.5*(donor[:,1-j,3:]+x[:,j,3:]))
        modified = x.copy()
        modified[:,:,3:] = 900.
        for key in ('upper_only','upper_plus_opposite_lower'):
            np.testing.assert_equal(gait.profiles(modified,donor)[key],z[key])

    def test_held_out_outcomes_and_views_do_not_change_fit(self):
        rng = np.random.default_rng(200)
        x = rng.normal(size=(50,2,6))
        y = rng.uniform(10,35,50)
        folds = np.arange(50)%5
        pred = gait.predict(x,x,y,folds)
        hold = folds==1
        new = x.copy()
        new[hold] += 100.
        changed = y.copy()
        changed[hold] += 15.
        alter = gait.predict(new,x,changed,folds)
        np.testing.assert_equal(pred[hold], alter[hold])
        self.assertGreater(abs(pred[~hold]-alter[~hold]).max(),.01)

    def test_repeated_same_view_cannot_supply_another_vote(self):
        rng = np.random.default_rng(41)
        x = rng.normal(size=(40,1,6))
        y = rng.uniform(15,30,40)
        folds = np.arange(40)%5
        pred = gait.predict(x,x,y,folds)
        z = np.repeat(x,2,axis=1)
        np.testing.assert_allclose(gait.predict(z,z,y,folds), np.repeat(pred,2,axis=1))
        panel = gait.paired(z,z,y,folds)
        diff = panel['change']['complete_plus_opposite_lower minus complete']
        self.assertEqual(diff['ci95'], [0.,0.])
        self.assertEqual(panel['scores']['complete']['mae'],
                         panel['scores']['complete_plus_opposite_lower']['mae'])
        self.assertEqual(gait.paired(z[:30],z[:30],y[:30],folds[:30]),dict(n=30))

    def test_group_report_reuses_predictions_and_hides_small_cells(self):
        rng = np.random.default_rng(57)
        x = rng.normal(size=(88,2,6))
        y = rng.uniform(15,30,88)
        folds = np.arange(88)%5
        group = np.arange(88)%2
        a = gait.paired(x,x+.1,y,folds,group)
        b = gait.paired(x,x+.1,y,folds,1-group)
        by_group = a.pop('posthoc_by_reported_sex_code')
        swapped = b.pop('posthoc_by_reported_sex_code')
        self.assertEqual(a,b)
        self.assertEqual(by_group['0'],swapped['1'])
        self.assertEqual(by_group['1'],swapped['0'])
        for name, scores in a['scores'].items():
            for metric in ('mae','bias'):
                avg = np.mean([p['scores'][name][metric] for p in by_group.values()])
                self.assertAlmostEqual(avg, scores[metric])
        small = gait.paired(x,x+.1,y,folds,(np.arange(88)<39).astype(int))
        self.assertEqual(small['posthoc_by_reported_sex_code']['1'], {'n':39})
        with self.assertRaises(ValueError):
            gait.paired(x,x+.1,y,folds,group+1)

    def test_aggregate_evidence_remains_separate_from_photos(self):
        data = json.loads((gait.HERE/'results/gait_control.json').read_text())
        self.assertTrue(data['simulated_missing_bands'])
        self.assertFalse(data['frozen_photo_model']['applicable'])
        self.assertEqual(data['frozen_photo_model']['predictions'],0)
        for panel in data['by_speed'].values():
            self.assertEqual(sum(panel['fold_sizes']),panel['n'])
            groups = panel['posthoc_by_reported_sex_code']
            self.assertEqual(set(groups),{'0','1'})
            self.assertEqual(sum(p['n'] for p in groups.values()), panel['n'])
            for name, scores in panel['scores'].items():
                for metric in ('mae','bias'):
                    total = sum(p['n']*p['scores'][name][metric] for p in groups.values())
                    self.assertAlmostEqual(total/panel['n'],scores[metric])
            self.assertAlmostEqual(panel['historical']['no_jacket_mae'],
                                   panel['scores']['both_complete']['mae'])
            for title, d in panel['change'].items():
                a,b = title.split(' minus ')
                expected = panel['scores'][a]['mae']-panel['scores'][b]['mae']
                self.assertAlmostEqual(d['mean'],expected)
                self.assertLessEqual(d['helped']+d['hurt'],panel['n'])


if __name__ == '__main__':
    unittest.main()
