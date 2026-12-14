"""Geometric checks with synthetic landmarks and known arm and torso boundaries."""
import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import anatomy
import media


def scene(*, angle=0, scale=1, arm=170, gap=0, top=0, bottom=340):
    """96 px torso, 112 px shoulder span, person mask including both arms."""
    rgb = np.full((340, 400, 3), 225, np.uint8)
    rgb[70:280, 120:280] = arm
    rgb[70:280, 152:248] = 45
    if gap:
        rgb[95:280, 152-gap:152] = 225
        rgb[95:280, 248:248+gap] = 225
    mask = (rgb[..., 0] != 225).astype(np.float32)
    k = np.ones((33, 4), float)
    for i, sign in enumerate((1, -1)):
        k[[11+i, 13+i, 15+i, 23+i], :2] = [
            (200+56*sign, 80), (200+64*sign, 168),
            (200+64*sign, 266), (200+32*sign, 240)]
    transform = cv2.getRotationMatrix2D((200, 160), angle, scale)
    rgb = cv2.warpAffine(rgb, transform, (400, 340), borderValue=(225, 225, 225))
    mask = cv2.warpAffine(mask, transform, (400, 340))
    k[:, :2] = k[:, :2] @ transform[:, :2].T + transform[:, 2] - [0, top]
    return media.align(rgb[top:bottom], (k, mask[top:bottom], .95, .99))


class AnatomyTests(unittest.TestCase):
    def rejected(self, obs, reason):
        result = anatomy.assess(obs)
        self.assertFalse(result['accepted'])
        self.assertIn(reason, result['reasons'])
        self.assertNotIn('widths', result)
        json.dumps(result, allow_nan=False)

    def test_attached_arms_and_detached_matching_arms(self):
        for arm, gap in ((170, 0), (45, 8)):
            with self.subTest(arm=arm, gap=gap):
                obs = scene(arm=arm, gap=gap)
                torso, *_ = anatomy.segment(obs)
                self.assertEqual(torso.dtype, bool)
                self.assertFalse(torso[obs['mask'] < 128].any())
                self.assertFalse(torso[:, media.MID+57:].any())
                self.assertFalse(torso[:, :media.MID-57].any())
                self.assertTrue(torso[anatomy.ROWS, media.MID].all())
                out = anatomy.assess(obs)
                self.assertTrue(out['accepted'], out)
                self.assertEqual(len(out['widths']), 6)
                # Allow one pixel per edge on the 160 px working grid.
                np.testing.assert_allclose(np.array(out['widths']) * 112, 96, atol=2)
                expected = np.zeros_like(torso)
                expected[anatomy.ROWS, media.MID-48:media.MID+48] = True
                iou = (torso & expected).sum() / (torso | expected).sum()
                self.assertGreater(iou, .97)
                json.dumps(out, allow_nan=False)

    def test_tapered_torso_has_six_ordered_measurements(self):
        obs = scene()
        half_widths = [50, 47, 41, 44, 48, 53]
        for rows, radius in zip(np.split(anatomy.ROWS, 6), half_widths):
            obs['rgb'][rows, media.MID-80:media.MID+80] = 170
            obs['rgb'][rows, media.MID-radius:media.MID+radius] = 45
        result = anatomy.assess(obs)
        self.assertTrue(result['accepted'], result)
        np.testing.assert_allclose(np.array(result['widths']) * 112,
                                   2*np.array(half_widths), atol=2)

    def test_ambiguous_attachment_does_not_create_an_edge(self):
        self.rejected(scene(arm=45), 'unresolved_boundary')
        # Even if most of the image is measurable, missing a whole band fails.
        obs = scene()
        obs['rgb'][88:125, media.MID-78:media.MID+78] = 45
        self.rejected(obs, 'unresolved_boundary')

    def test_shoulder_hip_alignment(self):
        baseline = anatomy.assess(scene())['widths']
        for angle, scale in ((-11, .8), (14, 1.18)):
            obs = scene(angle=angle, scale=scale)
            k = obs['joints']
            np.testing.assert_allclose(k[[11, 12], :2].mean(0), [0, 0], atol=1e-6)
            np.testing.assert_allclose(k[[23, 24], :2].mean(0), [0, 1], atol=1e-6)
            np.testing.assert_allclose(anatomy.assess(obs)['widths'], baseline, atol=.02)
        self.rejected(scene(angle=30), 'lean_or_twist')
        self.rejected(scene(scale=.4), 'torso_too_small')

    def test_crops_and_mask_occlusion(self):
        self.rejected(scene(top=120), 'cropped_torso')
        self.rejected(scene(bottom=210), 'cropped_torso')
        obs = scene()
        obs['mask'][100:130, media.MID-12:media.MID+12] = 0
        self.rejected(obs, 'mask_gap')

    def test_nonfrontal_hidden_and_crossing_arms(self):
        for index, column, value, reason in (
                (11, 0, .04, 'not_frontal'), (23, 0, -.18, 'not_frontal'),
                (15, 2, .12, 'arm_hidden'), (12, 3, .2, 'low_pose_confidence'),
                (15, 0, -.45, 'arm_crossing'), (14, 1, .05, 'raised_arm')):
            with self.subTest(reason=reason):
                obs = scene()
                obs['joints'][index, column] = value
                self.rejected(obs, reason)

    def test_image_quality_and_missing_pose(self):
        self.rejected(media.align(None, None), 'no_pose')
        self.rejected(media.align(None, None, ambiguous=True), 'multiple_people')
        self.rejected(media.align(None, (np.full((33, 4), np.nan),
                                        np.ones((2, 2)), .95, .99)), 'invalid_pose')
        obs = scene()
        obs['rgb'][:] = 250
        self.rejected(obs, 'exposure')
        obs = scene()
        obs['rgb'] = cv2.GaussianBlur(obs['rgb'], (31, 31), 8)
        self.rejected(obs, 'blur')

    def test_second_peak_vs_neighboring_anchors(self):
        class Stub:
            net = None
            anchors = np.array([[20., 30.], [22., 28.], [125., 30.]])
        detector = media.SceneDetector(Stub())
        points = np.tile([0., 0., 30., 30.], (3, 1))
        for third, ambiguous in ((2., True), (-4., False)):
            with patch.object(media.Detector, 'forward',
                              return_value=(points, np.array([6., 4., third]))):
                detector.forward(None)
                self.assertEqual(detector.ambiguous, ambiguous)


class PoolTests(unittest.TestCase):
    def test_short_or_ambiguous_video(self):
        ok = anatomy.assess(scene())
        no_pose = anatomy.assess(dict(error='no_pose'))
        profiles, qc = anatomy.pool([ok] * 3 + [no_pose] * 5)
        self.assertNotIn('video', profiles)
        self.assertIn('too_few_views', qc['reasons'])
        self.assertEqual((qc['sampled'], qc['usable']), (8, 3))
        self.assertEqual(qc['frame_rejections'], {'no_pose': 5})
        bad = anatomy.assess(dict(error='multiple_people'))
        profiles, qc = anatomy.pool([ok] * 6 + [bad])
        self.assertEqual(profiles, {})
        self.assertIn('multiple_people', qc['reasons'])

    def test_robust_pool_and_best_frame_separate(self):
        base = dict(anatomy.assess(scene()), quality=.8)
        best = dict(base, widths=[x+.01 for x in base['widths']], quality=.9)
        outlier = dict(base, widths=[1.26]*6)
        profiles, qc = anatomy.pool([base, best, base, base, outlier])
        self.assertEqual(qc['best_frame'], 1)
        self.assertEqual(qc['retained'], 4)
        self.assertEqual(profiles['photo'], best['widths'])
        np.testing.assert_allclose(profiles['video'], base['widths'])
        json.dumps([profiles, qc], allow_nan=False)

    def test_large_changes_in_shape_or_scale(self):
        base = anatomy.assess(scene())
        for change in (dict(widths=[1.26]*6), dict(metrics=dict(torso_px=320))):
            profiles, qc = anatomy.pool([base]*4 + [dict(base, **change)]*4)
            self.assertNotIn('video', profiles)
            self.assertIn('inconsistent_views', qc['reasons'])


if __name__ == '__main__':
    unittest.main()
