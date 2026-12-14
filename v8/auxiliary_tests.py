"""Synthetic checks for the auxiliary geometry diagnostic."""
import unittest
from unittest.mock import patch

import numpy as np

import auxiliary as aux


class AuxiliaryTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((64, 48, 3), np.uint8)
        self.k = np.zeros((25, 4))
        self.k[[11, 13, 15], 0] = [.4, .6, .6]
        self.k[[12, 14, 16], 0] = [-.4, -.6, -.6]
        self.k[13:17, 1] = [.5, .5, 1., 1.]
        n = len(aux.anatomy.ROWS)
        self.valid = np.ones(n, bool)
        self.joined = np.zeros(n, bool)
        self.cut = np.zeros(n, bool)
        self.edge = np.full(n, 40)

    def local(self):
        row = None, self.edge, self.edge, self.valid, self.joined, None, self.cut
        with patch.object(aux.anatomy, 'segment', return_value=row):
            return np.isfinite(aux._local(dict(joints=self.k))).tolist()

    def test_unjoined_uncut_rows_only(self):
        self.assertEqual(self.local(), [True]*6)
        self.joined[:18] = True
        self.cut[18:36] = True
        self.valid[36:48] = False
        self.valid[54:65] = False
        self.assertEqual(self.local(), [False]*3+[True]*3)

    def test_arm_projection_masks_only_nearby_rows(self):
        self.k[13, :2] = [.12, .4]
        result = self.local()
        self.assertFalse(result[0])
        self.assertTrue(result[-1])

    def test_repeatability_requires_enough_scales_and_bounded_widths(self):
        widths = np.full((5, 6), .6)
        widths[2:, 0] = np.nan
        widths[3:, 1] = np.nan
        widths[0, 2] = .69
        widths[:, 3] = .4
        widths[:, 4] = 1.5
        self.assertEqual(aux._repeatable(widths), [2, 6])

    def test_visibility_and_pose_are_mandatory(self):
        flags = ['raised_arm', 'arm_crossing', 'arms_asymmetric', 'not_frontal', 'arm_hidden']
        checks = [dict(reasons=[r]) for r in flags]
        summary = dict(reasons=['raised_arm', 'few_stable_scales'], passed_sizes=0)
        with (patch.object(aux.media, 'observe', return_value={}),
              patch.object(aux.portrait, 'assess', side_effect=checks*2),
              patch.object(aux.geometry, 'features', return_value=summary),
              patch.object(aux, '_local', return_value=np.full(6, .6)) as local):
            result = aux.inspect(self.image, None)
            self.assertEqual(result['count'], 6)
            self.assertEqual(result['portrait_passes'], 0)
            self.assertEqual(result['band_passes'], [3]*6)
            summary['reasons'] = ['multiple_people']
            self.assertEqual(aux.inspect(self.image, None)['count'], 0)
            self.assertEqual(local.call_count, 3)

    def test_stress_uses_intersection(self):
        rows = [dict(repeatable_bands=b) for b in [[1, 2], [1, 2], [2, 3], [2, 3]]]
        with patch.object(aux, '_inspect', side_effect=[(r, np.full((5, 6), .7)) for r in rows]):
            result = aux.audit(self.image, None, stress=True)
            self.assertEqual(result['common_bands'], [2])
            self.assertEqual(result['stable_bands'], [2])

    def test_repeatable_detection_can_still_disagree_across_transforms(self):
        rows = [(dict(repeatable_bands=[1]), np.full((5, 6), x)) for x in (.7, .7, .9, .9)]
        with patch.object(aux, '_inspect', side_effect=rows):
            result = aux.audit(self.image, None, stress=True)
            self.assertEqual(result['common_bands'], [1])
            self.assertEqual(result['stable_bands'], [])


if __name__ == '__main__':
    unittest.main()
