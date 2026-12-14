"""Synthetic geometry, guarding and aggregate regression tests. No private inputs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

import capture
import extension
import infer10
import lower
import trial10
import analysis10


def silhouette(gap=12):
    k = np.ones((33, 4))
    k[:, :2] = 0.
    for side, sign in enumerate((1, -1)):
        for j, x, y in [(11, .35, 0), (13, .55, .55), (15, .56, 1.), (17, .56, 1.12),
                        (19, .56, 1.17), (21, .55, 1.15), (23, .18, 1.), (25, .19, 1.80)]:
            k[j+side, :2] = (x*sign, y)
    mask = np.zeros((capture.BOTTOM, 257), np.int16)
    mask[:216, 70:187] = 255
    mask[216:, 72:185] = 255
    if gap:
        mask[216:, 128-gap:128+gap] = 0
    rgb = np.repeat(np.where(mask >= 128, 194, 55).astype(np.uint8)[:, :, None], 3, axis=2)
    return dict(extended_mask=mask, extended_rgb=rgb, mask=mask[:193], rgb=rgb[:193],
                joints=k, det=1., conf=1., length=160., upright=1.)


def fake(hip, thigh, q=.75):
    return dict(lower=dict(hip=hip, thigh=thigh), portrait=[.6]*12, technical=q)


class Geometry(TestCase):
    def test_true_gap_removed(self):
        shape = lower.single(silhouette())
        self.assertAlmostEqual(shape['hip'], .73, delta=.04)
        self.assertAlmostEqual(shape['thigh'], .55, delta=.04)
        self.assertAlmostEqual(lower.single(silhouette(0))['thigh']-shape['thigh'], 24/160, delta=.01)

    def test_no_edge_no_measurement(self):
        o = silhouette()
        o['extended_mask'][:, 185:] = -255
        self.assertIsNone(lower.single(o)['hip'])
        self.assertIsNone(lower.single(o)['thigh'])
        o = silhouette()
        o['extended_rgb'][200:] = 100
        self.assertIsNone(lower.single(o)['thigh'])

    def test_crossed_or_missing_knee(self):
        for issue in ('cross', 'confidence', 'crop'):
            o = silhouette()
            if issue == 'cross':
                o['joints'][[25, 26]] = o['joints'][[26, 25]]
            elif issue == 'confidence':
                o['joints'][25, 2] = .1
            else:
                o['extended_mask'][270:] = -255
            self.assertIsNone(lower.single(o)['thigh'])
            self.assertIsNotNone(lower.single(o)['hip'])

    def test_hand_in_the_way(self):
        o = silhouette()
        o['joints'][[15, 17, 19, 21], 0] = .31
        o['joints'][[17, 19, 21], 1] = 1.34
        self.assertIsNone(lower.single(o)['hip'])

    def test_stability_and_multiple_people(self):
        o = silhouette()
        self.assertIsNotNone(lower.consensus([o]*5)['hip'])
        self.assertIsNone(lower.consensus([o]*4+[dict(error='multiple_people')])['hip'])
        self.assertIsNone(lower.merge([.58, .59, .73, .60, None]))
        self.assertIsNone(lower.merge([.6, .6, None, None, None]))
        self.assertAlmostEqual(lower.merge([.59, .6, .61, None, None]), .6)


class Fusion(TestCase):
    def test_pool_complementary_and_order(self):
        views = [fake(.73, None), fake(None, .53)]
        x = extension.pool(views)
        np.testing.assert_allclose(x['x'], [.73, .73/.6, .53, .53/.6])
        self.assertTrue(np.isnan(x['single']).all())
        self.assertEqual(x['complete'], 0)
        np.testing.assert_array_equal(x['x'], extension.pool(views[::-1])['x'])
        with self.assertRaises(ValueError):
            extension.pool(views[:1])

    def test_training_only_support(self):
        rows = [dict(i=i, x=extension.vector(fake(.5+.004*i, None if i < 10 else .42+.003*i)),
                     baseline=20.) for i in range(48)]
        target = np.linspace(18., 30., 60)
        fit = extension.train(rows, target)
        self.assertEqual(set(fit['blocks']), {'hip'})
        target[48:] += 50
        self.assertEqual(fit, extension.train(rows, target))
        with self.assertRaises(ValueError):
            extension.train(rows+[rows[0]], target)
        x = rows[1]['x']
        self.assertEqual(extension.apply(fit, x, 20, [15, 30])[1], ['hip'])
        self.assertEqual(extension.apply(fit, x, 20, [19.999, 20.001]), (20, []))
        self.assertEqual(extension.apply(fit, x+2, 20, [15, 30]), (20, []))
        self.assertEqual(extension.apply(fit, np.full(4, np.nan), 20, [15, 30]), (20, []))

    def test_adult_weight_and_small_cells(self):
        sex = np.arange(20) % 2
        y = np.full(20, 20.)
        rows = [dict(i=i, pred=dict(v9=22., both=19.)) for i in range(20)]
        args = y, sex, ('v9', 'both'), [('both', 'v9')]
        report = analysis10.summarize(rows, *args)
        self.assertNotIn('scores', report['women'])
        self.assertEqual(report['all']['change']['both_minus_v9']['ci95'], [-1, -1])
        with self.assertRaises(ValueError):
            analysis10.summarize(rows+[rows[0]], *args)

    def test_reflected_duplicate(self):
        with TemporaryDirectory() as tmp:
            images = [Path(tmp)/name for name in ('a.png', 'b.png')]
            rgb = np.arange(576, dtype=np.uint8).reshape(8, 24, 3)
            for path, x in zip(images, (rgb, rgb[:, ::-1])):
                Image.fromarray(x).save(path)
            with patch.object(capture, 'measure', return_value=dict(reasons=[], contour=None, lower=dict(hip=None, thigh=None))):
                self.assertEqual(infer10.analyze(images, detector=object())['reason'], 'duplicate_input')

    def test_weights_and_artifact_hashes(self):
        _, fits = infer10.load()
        self.assertEqual(set(fits['full']['blocks']), {'hip', 'thigh'})
        self.assertEqual(set(fits['crop']['blocks']), {'hip'})
        with TemporaryDirectory() as tmp:
            for name in ('weights.json', 'study.json'):
                (Path(tmp)/name).write_bytes((trial10.OUT/name).read_bytes()+b' ')
            with self.assertRaises(ValueError):
                infer10.load(Path(tmp))

    def test_audit(self):
        report = json.loads((trial10.OUT/'study.json').read_text())
        old = json.loads((trial10.v9.OUT/'study.json').read_text())
        for k in ('full', 'crop'):
            trial10.verify(report[k], old, k)
            for panel in ('all', 'pair', 'first_two'):
                s = report[k][panel]['supported']
                self.assertEqual(s['women']['n']+s['men']['n'], s['all']['n'])
                for group in ('women', 'men', 'all'):
                    r = s[group]
                    d = r['change']['both_minus_v9']
                    self.assertEqual(d['helped']+d['hurt']+d['unchanged'], r['n'])
                    self.assertAlmostEqual(d['mean'], r['scores']['both']['mae']-r['scores']['v9']['mae'])
                    self.assertAlmostEqual(r['signed_shift']['mean'], r['scores']['both']['bias']-r['scores']['v9']['bias'])
