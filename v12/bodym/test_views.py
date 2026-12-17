"""Synthetic and aggregate tests. No local BodyM files are required."""
import json
import unittest

import numpy as np

if __package__:
    from . import paired_views as pv
else:
    import paired_views as pv


def example_groups(n=90):
    rng = np.random.default_rng(172)
    groups = []
    for i in range(n):
        # Only the side contains information about the three synthetic targets.
        depth = rng.uniform(.35, .75)
        x = rng.uniform(.35, .75, (1+i % 3, pv.WIDTH*2))
        x[:, pv.WIDTH:] = depth
        groups.append((x, np.exp(depth * np.array([.4, .2, .3])-1)))
    return groups


class PairedViewsTests(unittest.TestCase):
    def test_anchor_selection_and_exclusions(self):
        x = np.ones(pv.WIDTH)
        entries = list(enumerate(['a', 'a', 'a', 'b', 'c', 'd', 'e', 'f']))
        keys = [('f', 'z'), ('f', 'v'), ('f', 'v'), ('t', 'u'), ('p', 'k'),
                ('w', 'h'), ('w', 'r'), ('j', 's')]
        rows = [((f, x), (s, x*(i+1))) for i, (f, s) in enumerate(keys)]
        rows[-1] = (('j', x), ('s', None))
        kept, counts, all_seen = pv.anchors(entries, rows, {'b'}, {'k'})
        self.assertEqual(counts, dict(used=1, repeated_front=1, duplicate_pair=1, earlier_subject=1,
                                      earlier_pixels=1, ambiguous_owner=2, incomplete_outline=1))
        self.assertEqual(list(kept), ['a'])
        self.assertEqual(kept['a']['f'][0], 'v')
        np.testing.assert_array_equal(kept['a']['f'][1], np.r_[x, 2*x])
        self.assertEqual(all_seen, {key for pair in keys for key in pair})

    def test_baseline_uses_front_only(self):
        groups = example_groups()
        front = pv.fit(groups, False, 'ridge', .01)
        paired = pv.fit(groups, True, 'ridge', .01)
        x = groups[1][0]
        np.testing.assert_array_equal(pv.predict(front, x), pv.predict(front, x[:, :pv.WIDTH]))
        with self.assertRaises(ValueError):
            pv.predict(paired, x[:, :pv.WIDTH])
        held = pv.evaluate(groups, dict(front=front, front_side=paired))
        self.assertEqual(held['one_front']['people'], 90)
        self.assertEqual(held['two_front_control']['people'], 60)
        self.assertLess(held['one_front']['paired_minus_baseline']['average']['ci95'][1], 0)

    def test_person_weighted_scaling_and_losses(self):
        groups = example_groups(5)
        model = pv.fit(groups, True, 'ridge', .1)
        np.testing.assert_allclose(model['center'], np.mean([x.mean(0) for x, _ in groups], 0))
        expected = [abs(pv.predict(model, x)-target).mean(0) for x, target in groups]
        np.testing.assert_allclose(pv.errors(model, groups), expected)
        with self.assertRaises(ValueError):
            pv.two_front_error(model, groups[0])
        x, y = groups[2]
        front = pv.fit(groups, False, 'ridge', .1)
        p = pv.predict(front, x)
        expected = np.mean([abs((p[a]+p[b])/2-y) for a, b in [(0, 1), (0, 2), (1, 2)]], 0)
        np.testing.assert_allclose(pv.two_front_error(front, groups[2]), expected)

    def test_network_gradient_at_both_widths(self):
        rng = np.random.default_rng(27)
        for width in (pv.WIDTH, 2*pv.WIDTH):
            n = (width+1)*pv.v8.HIDDEN + (pv.v8.HIDDEN+1)*pv.v8.OUTPUTS
            params = rng.normal(0, .1, n)
            args = (rng.normal(size=(10, width)), rng.normal(size=(10, 3)), np.full(10, .1), .003)
            direction = rng.normal(size=n)
            step = 1e-6 * direction
            diff = pv.objective(params+step, *args)[0] - pv.objective(params-step, *args)[0]
            self.assertAlmostEqual(diff / 2e-6, pv.objective(params, *args)[1] @ direction, places=6)

    def test_release_counts_and_front_parity(self):
        result = json.loads((pv.HERE/'results.json').read_text())
        prior = json.loads((pv.v8.WEIGHTS.parent/'bodym_study.json').read_text())
        for split in ('train', 'testA', 'testB'):
            panel = result[split]
            self.assertEqual(sum(panel['pair_counts'].values()), panel['source_pairs'])
            self.assertEqual(panel['shared_keys_with_earlier'], int(split == 'testB'))
            if split != 'testB':
                self.assertEqual(panel['people'], prior[split]['people'])
                self.assertEqual(panel['pair_counts']['used'], prior[split]['front_masks'])
        for family in ('ridge', 'shared'):
            for key in pv.TASKS:
                self.assertAlmostEqual(result['testA'][family]['one_front']['front'][key],
                                       prior['testA']['mae'][family][key], places=7)

    def test_paired_differences_in_release(self):
        result = json.loads((pv.HERE/'results.json').read_text())
        for split in ('testA', 'testB'):
            for family in ('shared', 'ridge'):
                block = result[split][family]
                self.assertEqual(block['one_front']['people'], result[split]['people'])
                self.assertLessEqual(block['two_front_control']['people'], result[split]['people'])
                for comparison, baseline in [('one_front', 'front'), ('two_front_control', 'two_front')]:
                    panel = block[comparison]
                    for key in pv.TASKS:
                        self.assertAlmostEqual(panel['front_side'][key]-panel[baseline][key],
                                               panel['paired_minus_baseline'][key]['mean'])


if __name__ == '__main__':
    unittest.main()
