"""No private data required. Check the shared encoder and released aggregate evidence."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import bodym as b


def synthetic():
    rng = np.random.default_rng(72)
    groups = []
    for i in range(48):
        a = .3 + .45*i/48
        x = np.clip(a+rng.normal(0, .02, (1+i%3, b.INPUTS)), .2, 1.)
        target = np.array([.2+.6*a, .3+.5*a, .36+.38*a])
        groups.append((x, target))
    return groups


class ShapeTests(unittest.TestCase):
    def test_table_joins_by_key_and_height(self):
        a = dict(subject_id='x', waist='70', hip='96', chest='84', height='160')
        y = b._labels([a], {'x'})
        np.testing.assert_allclose(y['x'], np.array([70, 96, 84])/160)
        for rows in ([a,a], [], [dict(a, waist='nan')], [dict(a, height='0')]):
            with self.assertRaises(ValueError):
                b._labels(rows, {'x'})

    def test_deduplication_and_overlap(self):
        x = np.ones(b.INPUTS)
        entries = [(str(i), p) for i,p in enumerate(['a','a','a','a','b','c','d'])]
        keys = [('1','2'), ('1','3'), ('1','3'), ('4','5'), ('6','7'), ('6','8'), ('9','A')]
        pairs = [((f,x), (s,x)) for f,s in keys]
        pairs[-1] = (('9',None), ('A',x))
        fronts, counts, pixels = b._group(entries, pairs, {'5'})
        self.assertEqual(list(fronts), ['a'])
        self.assertEqual(len(fronts['a']), 1)
        self.assertIn('7', pixels)
        self.assertEqual(counts, dict(accepted_pairs=2, duplicate_pair=1,
                                    overlap_with_training_pixels=1, ambiguous_pixels=2,
                                    incomplete_outline=1))

    def test_objective_and_subject_weight(self):
        groups = synthetic()
        model, z, y, w = b._prepare(groups)
        count = np.array([len(x) for x,_ in groups])
        np.testing.assert_allclose(np.add.reduceat(w, np.r_[0, count.cumsum()[:-1]]), 1/len(groups))
        n = (b.INPUTS+1)*b.HIDDEN + (b.HIDDEN+1)*b.OUTPUTS
        rng = np.random.default_rng(68)
        params = rng.normal(0, .1, n)
        for direction in rng.normal(size=(3,n)):
            def loss(d):
                return b._loss(params+d*direction, z, y, w, .003)
            finite_difference = (loss(1e-6)[0]-loss(-1e-6)[0])/(2e-6)
            self.assertAlmostEqual(loss(0)[1] @ direction, finite_difference, places=6)

    def test_shared_fit_and_shape(self):
        train = synthetic()
        model = b.fit(train, .03)
        x = train[1][0]
        self.assertEqual(b.encode(model, x).shape, (2,3))
        self.assertEqual(b.encode(model, x[0]).shape, (3,))
        np.testing.assert_allclose(b.encode(model, x[0]), b.encode(model,x)[0])
        self.assertLess(b.losses(model, train).mean(), .02)
        for bad in (np.ones(23), np.zeros(24), np.full(24, np.nan), np.ones((1,1,24))):
            with self.assertRaises(ValueError):
                b.encode(model, bad)

    def test_loader_rejects_incompatible_parameters(self):
        model = b.fit(synthetic(), .03)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'bodym_weights.json'
            b.save(path.parent, model, {})
            np.testing.assert_allclose(b.encode(b.load(path), model['center']),
                                       b.encode(model, model['center']))
            valid = json.loads(path.read_text())
            for key, bad in [('fields',list(reversed(b.FIELDS))), ('scale',[0.]*24),
                             ('front',[0.]*24), ('base',[np.nan]*3), ('people',True),
                             ('converged',False)]:
                path.write_text(json.dumps(dict(valid, **{key:bad})))
                with self.assertRaises(ValueError):
                    b.load(path)

    def test_report_matches_weights_and_v7_splits(self):
        model = b.load()
        report = json.loads((b.WEIGHTS.parent/'bodym_study.json').read_text())
        v7 = json.loads((b.silhouette.WEIGHTS.parent/'silhouette_study.json').read_text())
        self.assertEqual(report['fields'], list(b.FIELDS))
        self.assertEqual(model['people'], report['train']['people'])
        self.assertEqual(model['penalty'], report['train']['shared_penalty'])
        for split in b.silhouette.SPLITS:
            for key in ('source_pairs', 'source_people', 'people', 'front_masks', 'pair_counts'):
                self.assertEqual(report[split][key], v7[split][key])
            if split != 'train':
                mae = report[split]['mae']
                for key in (*b.FIELDS, 'average'):
                    self.assertAlmostEqual(mae['shared'][key]-mae['ridge'][key],
                                           mae['shared_minus_ridge'][key]['mean'])
                self.assertLess(mae['shared_minus_training_mean']['average']['ci95'][1], 0)


if __name__ == '__main__':
    unittest.main()
