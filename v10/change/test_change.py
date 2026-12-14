"""Synthetic controls and regression checks for the one-visit aggregate."""
from itertools import combinations, permutations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

if __package__:
    from . import change, framing
else:
    import change
    import framing


class Arithmetic(unittest.TestCase):
    def test_offset_and_equal_budget(self):
        # Static -1/+1 offsets. Opposite directional switches cannot cancel in MAE.
        before = np.array([19., 21.])
        np.testing.assert_allclose(change.change_loss(before, before, 0), [0., 2.])
        np.testing.assert_allclose(change.change_loss(before, before+3, 3), [0., 2.])
        np.testing.assert_allclose(change.change_loss(before, before+3, 0), [3., 3.])
        # Four setups, two photos at each visit and no biological change.
        values = np.array([[[19, 19, 21, 21], [19, 19, 21, 21]]])
        calc = change.losses(values, np.zeros(1), 0, 2)
        np.testing.assert_allclose(calc[0], [0, 2/3, 0, 0])

    def test_brute_force(self):
        rng = np.random.default_rng(2)
        p = rng.normal(25, 3, (9, 2, 6))
        y = rng.normal(size=len(p))
        for k in (2, 3, 4):
            groups = list(combinations(range(p.shape[2]), k))
            matched = [abs(p[:, 1, idx].mean(axis=1)-p[:, 0, idx].mean(axis=1)-y) for idx in groups]
            unmatched = [abs(p[:, 1, b].mean(axis=1)-p[:, 0, a].mean(axis=1)-y)
                         for a, b in permutations(groups, 2)]
            exact = np.array([np.mean(matched, 0), np.mean(unmatched, 0),
                              abs(p[:, 1, 2]-p[:, 0, 2]-y), abs(y)]).T
            np.testing.assert_allclose(change.losses(p, y, 2, k), exact, atol=1e-10)

    def test_decision_needs_both(self):
        for row, ok in [([0, 1, .5, 1], True), ([1, 2, 0, 2], False),
                        ([.1, 2, 1, 0], False), ([.1, .7, .1, .2], False)]:
            losses = np.tile(row, (40, 1))
            summary = change.summary(losses, 49)
            self.assertEqual(summary['beats_both_simple_baselines'], ok)
            self.assertEqual(summary['compared'], 40)
            self.assertNotIn('mae', change.summary(losses[:-1], 49))

    def test_framing(self):
        pool = np.array([[[19, 19], [19, 19]], [[21, 21], [21, 21]]])
        stats = framing.drift(pool)
        self.assertEqual(stats['pair_matched'], 0)
        self.assertEqual(stats['pair_switched'], 2)
        self.assertEqual(stats['single_switched'], 2)
        self.assertNotIn('mean_absolute_drift', framing.summarize([stats]*14, 30))

    def test_framing_regression(self):
        result = json.loads((framing.HERE/'framing.json').read_text())
        self.assertEqual(result['visits_per_adult'], 1)
        self.assertFalse(result['longitudinal_validation'])
        prior = json.loads((change.ROOT/'v6/results/calibration.json').read_text())['matched_framing']
        n = result['all']['n']
        self.assertEqual(n, result['men']['n']+result['women']['n'])
        for kind in ('full', 'crop'):
            self.assertEqual(prior[kind+'_changed_vs_consistent']['n'], n)
        for metric, old in [('pair_switched', 'first'), ('pair_matched', 'second')]:
            self.assertAlmostEqual(result['all']['mean_absolute_drift'][metric],
                                   np.mean([v[old] for v in prior.values()]))
            self.assertAlmostEqual(result['all']['mean_absolute_drift'][metric],
                sum(result[g]['mean_absolute_drift'][metric]*result[g]['n'] for g in ('women','men'))/n)

    def test_development_choice_and_uncertainty(self):
        x = np.array([[[20., 20., 20.], [21., 22., 23.]]])
        self.assertEqual(change.development_choice(x, np.array([3.])), 2)
        self.assertEqual(change.development_choice(x, np.array([1.5])), 0)
        errors = np.tile([1., 2., 2., 3.], (40, 1))
        errors[0, 0] = 37.
        s = change.summary(errors, 41)
        self.assertTrue(s['beats_both_simple_baselines'])
        self.assertEqual(s['decision'], 'lower_mae_uncertain')


class Intake(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.images, self.refs = root/'images.csv', root/'refs.csv'
        self.desc, self.labels = [change.IMAGES], [change.external.REFERENCES]
        for i, split in enumerate(['development', 'test', 'test']):
            for j, day in enumerate(['2026-02-02', '2026-01-01']):
                key = f'private{i},v{j},{day}'
                self.labels.append(key+f',DXA,scanner,{22-j},yes,yes,yes')
                for v, height in enumerate(['a', 'b', 'c']):
                    value = 6*i+3*j+v
                    name = f'img{value}.png'
                    rgb = np.full((32, 32, 3), value, np.uint8)
                    rgb[0, 0, 0] = 255
                    Image.fromarray(rgb).save(root/name)
                    self.desc.append(key+f',{split},unknown,{height},front,{name}')
        self.write()

    def write(self):
        self.images.write_text('\n'.join(self.desc)+'\n')
        self.refs.write_text('\n'.join(self.labels)+'\n')

    def freeze(self):
        return change.evaluate(self.images, 2, confirmed=True)['selection_sha256']

    def run_with_stub(self, digest=None):
        if digest is None:
            digest = self.freeze()

        def score(rgb):
            pixel = int(rgb[-1, -1, 0])
            # Only setup b changes by +1 for the development adult.
            return None if pixel == 14 else 20.+(pixel == 1)

        with patch.object(change, 'frozen_scorer', return_value=score):
            return change.evaluate(self.images, 2, confirmed=True, references=self.refs, expected=digest)

    def test_no_test_selection_and_privacy(self):
        result = self.run_with_stub()
        self.assertEqual(result['coverage']['test']['unsupported'], 1)
        self.assertEqual(result['test']['compared'], 1)
        self.assertEqual(result['development_selected_setup']['height_code'], 'b')
        self.assertNotIn('private', json.dumps(result))
        self.assertNotIn('2026-01-01', json.dumps(result))
        self.labels[3] = self.labels[3].replace(',22,', ',41,')
        self.write()
        self.assertEqual(self.run_with_stub(), result)

    def test_missing_and_tamper(self):
        frozen = self.freeze()
        self.desc[-1] = self.desc[-1].replace('img17.png', '-')
        self.write()
        with self.assertRaises(change.Invalid):
            self.run_with_stub(frozen)
        self.assertEqual(self.run_with_stub()['coverage']['test']['missing'], 1)

    def test_bad_manifest(self):
        with self.assertRaises(change.Invalid):
            change.evaluate(self.images, 2)
        with self.assertRaises(change.Invalid):
            change.evaluate(self.images, 3, confirmed=True)
        orig = self.desc[1]
        for x in (orig.replace('img0.png', '../other.png'), orig.replace('development', 'test'),
                  orig.replace('img0.png', 'img2.png'), orig.replace('2026-02-02', '2026-01-01')):
            self.desc[1] = x
            self.write()
            with self.assertRaises(change.Invalid):
                self.freeze()

    def test_wrong_reference(self):
        row = self.labels[1]
        for key, value in [('DXA', 'BIA'), ('2026-02-02', '2026-02-03'), ('scanner', 'other'),
                           (',yes,yes,yes', ',yes,no,yes')]:
            self.labels[1] = row.replace(key, value)
            self.write()
            with self.assertRaises(change.Invalid):
                self.run_with_stub()

    def test_mirror(self):
        root = self.images.parent
        with Image.open(root/'img0.png') as src:
            src.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(root/'img17.png')
        with self.assertRaises(change.Invalid):
            self.freeze()


if __name__ == '__main__':
    unittest.main()
