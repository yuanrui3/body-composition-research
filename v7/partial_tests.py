"""Synthetic checks for geometry-only detector retry, with no private JPEGs."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import partial


def ok(width=1.):
    return dict(accepted=True, metrics=dict(shoulder_span=.7), quality=.9, outer=.92,
                warnings=[], reasons=[], widths=[width]*6)


def bad(*reasons):
    return dict(accepted=False, reasons=list(reasons), metrics={}, warnings=[])


class RetryTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((100, 80, 3), np.uint8)
        self.pose = SimpleNamespace(det=SimpleNamespace(ambiguous=False))

    def test_detection_mapped_to_original_pixels(self):
        joints = np.ones((33, 4), float)
        joints[:, :2] = [25., 70.]

        def infer(expanded):
            self.assertEqual(expanded.shape, (120, 96, 3))
            p = np.zeros(expanded.shape[:2], float)
            p[10:110, 8:88] = .95
            return joints, p, .91, .92
        self.pose.infer = infer
        with patch.object(partial.media, 'align', return_value=dict(error='no_pose')) as alignment:
            partial.alternate(self.rgb, self.pose, 'pad')
        rgb, (k, mask, ds, ps), ambiguous = alignment.call_args.args
        self.assertIs(rgb, self.rgb)
        self.assertFalse(ambiguous)
        np.testing.assert_array_equal(joints[11, :2], [25., 70.])
        np.testing.assert_array_equal(k[11, :2], [17., 60.])
        self.assertEqual(mask.shape, self.rgb.shape[:2])
        self.assertTrue(np.all(mask == .95))
        self.assertEqual((ds, ps), (.91, .92))

    def retry(self, views, retries):
        with patch.object(partial, 'alternate', side_effect=retries) as mock:
            result = partial.combine([self.rgb]*5, views, self.pose)
        self.assertTrue(result['geometry_only'])
        for key in ('features', 'widths', 'experimental_bia_pct', 'scales'):
            self.assertNotIn(key, result)
        return result, mock.call_count

    def test_native_ambiguity_or_pose_failure_blocks_recovery(self):
        for reason in ('cropped_torso', 'lean_or_twist', 'not_frontal', 'blur', 'arm_crossing'):
            r, calls = self.retry([bad('low_pose_confidence', reason)]+[ok()]*4, [])
            self.assertFalse(r['accepted'])
            self.assertEqual(calls, 0)
        r, calls = self.retry([bad('no_pose'), bad('multiple_people')]+[ok()]*3, [])
        self.assertIn('multiple_people', r['reasons'])
        self.assertEqual(calls, 0)

    def test_ambiguity_in_any_retry_vetoes_all(self):
        r, calls = self.retry([bad('no_pose')]*5, [ok()]*4+[bad('multiple_people')])
        self.assertEqual(calls, 5)
        self.assertFalse(r['accepted'])
        self.assertIn('multiple_people', r['reasons'])

    def test_native_measurements_preserved(self):
        r, calls = self.retry([ok()]*3+[bad('no_pose')]*2, [])
        self.assertTrue(r['accepted'])
        self.assertIsNone(r['retry'])
        self.assertEqual(calls, 0)
        r, calls = self.retry([bad('no_pose'), ok(), ok(), bad('blur'), bad('not_frontal')], [ok()])
        self.assertEqual(calls, 1)
        self.assertFalse(r['original_accepted'])
        self.assertEqual(r['retry'], 'pad')
        self.assertTrue(r['accepted'])
        self.assertEqual(r['passed_sizes'], 3)

    def test_consensus_rejects_insufficient_unsteady_or_missing_primary(self):
        for result in ([ok()]*2+[bad('blur')]*3, [ok()]*4+[ok(1.5)],
                       [bad('unresolved_boundary')]+[ok()]*4):
            r, _ = self.retry([bad('no_pose')]*5, result)
            self.assertFalse(r['accepted'])

    def test_mirror_keeps_geometry_only(self):
        with patch.object(partial.portrait, 'observe', return_value=ok()) as observed:
            self.rgb[:, 0] = 33
            partial.alternate(self.rgb, self.pose, 'flip')
        np.testing.assert_array_equal(observed.call_args.args[0], self.rgb[:, ::-1])
        r, calls = self.retry([ok()]*2+[bad('unresolved_boundary')]*3, [ok()]*3)
        self.assertEqual(calls, 3)
        self.assertTrue(r['accepted'])
        self.assertEqual(r['retry'], 'flip')


if __name__ == '__main__':
    unittest.main()
