"""Synthetic tests of the set features and weighting controls."""
import itertools
import unittest

import numpy as np

import pooling


class PoolingTests(unittest.TestCase):
    def setUp(self):
        self.q = np.array([.8, .8, .9, .75])
        self.pose = np.array([[.7, 0, 0, 0, 0], [.7, 0, 0, 0, 0],
                              [.8, .05, .03, .13, .02], [.64, 0, .01, .02, -.07]])
        self.x = np.random.default_rng(218).uniform(.35, .85, size=(4, 19))

    def test_both_feature_sets(self):
        for size in (16, 19):
            names = [f'feature_{i}' for i in range(size)]
            fields = pooling.fields(names)
            self.assertEqual(fields[-4:], pooling.EXTRA)
            self.assertEqual(fields[0], 'pooled_feature_0')
            self.assertEqual(len(fields), size+4)
            x = self.x[:, :size]
            result = pooling.design(x, self.q, self.pose)
            self.assertEqual(result.shape, (len(fields),))
            self.assertTrue(np.isfinite(result).all())
            weight = pooling.weights(self.q, self.pose, 'diverse')
            np.testing.assert_allclose(result[:size], weight @ x)
            self.assertTrue((result[-4:] >= 0).all())
            self.assertLessEqual(result[-1], 1.)

    def test_permutation_invariance_with_quality_and_pose_ties(self):
        expected = pooling.design(self.x, self.q, self.pose)
        for sequence in itertools.permutations(range(4)):
            ids = list(sequence)
            q, pose = self.q[ids], self.pose[ids]
            np.testing.assert_array_equal(pooling.design(self.x[ids], q, pose), expected)
            for mode in ('mean', 'quality', 'diverse'):
                weights = pooling.weights(q, pose, mode)
                self.assertAlmostEqual(weights.sum(), 1.)
                self.assertTrue((weights > 0).all())
                np.testing.assert_array_equal(weights, pooling.weights(self.q, self.pose, mode)[ids])

    def test_quality_control_and_pair_symmetry(self):
        q, pose = self.q[[0, 2]], self.pose[[0, 2]]
        np.testing.assert_allclose(pooling.weights(q, pose, 'mean'), [.5, .5])
        for mode in ('quality', 'diverse'):
            np.testing.assert_allclose(pooling.weights(q, pose, mode), [1/3, 2/3])

    def test_redundant_burst_gives_more_weight_to_complementary_view(self):
        pose = np.array([[.7, 0, 0, 0, 0]]*3 + [[.8, .1, 0, 0, 0]])
        q = np.full(4, .75)
        w = pooling.weights(q, pose, 'diverse')
        ratio = (3+np.exp(-1))/(1+3*np.exp(-1))
        self.assertAlmostEqual(w[-1]/w[0], ratio)
        self.assertGreater(w[-1], .25)
        np.testing.assert_allclose(w[:3], w[0])
        x = pooling.design(self.x, q, pose)
        self.assertAlmostEqual(x[-1], .5*(1-np.exp(-1)))

    def test_same_mean_distinct_set(self):
        a = np.full((2, 16), .6)
        b = a.copy()
        b[0, :6] -= .06
        b[1, :6] += .06
        repeated = pooling.design(a, self.q[:2], self.pose[:2])
        mixed = pooling.design(b, self.q[:2], self.pose[:2])
        np.testing.assert_array_equal(repeated[-4:], np.zeros(4))
        np.testing.assert_allclose(repeated[:-4], mixed[:-4])
        np.testing.assert_allclose(mixed[-4:], [.06, 0, 0, 0])

    def test_multiple_blocks(self):
        poses = np.repeat(self.pose, 120, axis=0)
        scores = np.repeat(self.q, 120)
        expected = pooling.weights(self.q, self.pose, 'diverse')
        result = pooling.weights(scores, poses, 'diverse')
        np.testing.assert_allclose(result.reshape(4, 120).sum(1), expected)

    def test_fail_closed(self):
        for q, pose in ((self.q[:1], self.pose[:1]), (self.q, self.pose[:, :4]),
                        (self.q[:, None], self.pose), (self.q, self.pose[:2]),
                        (self.q*2, self.pose), (-self.q, self.pose),
                        (self.q*np.nan, self.pose), (self.q, self.pose*np.nan),
                        (['0.1']*4, self.pose)):
            with self.assertRaises(ValueError):
                pooling.weights(q, pose, 'mean')
            with self.assertRaises(ValueError):
                pooling.design(self.x, q, pose)
        for bad in (self.x[:, :12], self.x[:2], self.x*np.inf, self.x.astype(bool)):
            with self.assertRaises(ValueError):
                pooling.design(bad, self.q, self.pose)
        with self.assertRaises(ValueError):
            pooling.weights(self.q, self.pose, 'unknown')
        for names in (['a']*16, ['a', 'b'], [None]*19):
            with self.assertRaises(ValueError):
                pooling.fields(names)


if __name__ == '__main__':
    unittest.main()
