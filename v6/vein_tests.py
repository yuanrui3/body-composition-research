"""Run with python -m unittest vein_tests."""
import json
import unittest
import numpy as np
from vascular import features,response


class TestVascular(unittest.TestCase):
    def test_qc(self):
        for a in [np.zeros((10,100,3),np.uint8), np.zeros((120,120,3),np.uint8),
                  np.full((100,100,3),140,np.uint8), np.ones((30,30)), None]:
            self.assertIsNone(features(a)['vein_score'])

    def test_metrics(self):
        from vein_eval import metrics
        y=np.array([0,0,1,1],bool)
        self.assertEqual(metrics(y,np.arange(4.))['average_precision'],1.)
        self.assertEqual(metrics(y,np.ones(4))['auroc'],.5)
        self.assertEqual(metrics(y,np.ones(4))['average_precision'],.5)
        self.assertEqual(metrics(y,-np.arange(4.))['auroc'],0.)

    def test_file_pair(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from PIL import Image
        from vein_eval import evaluate
        with TemporaryDirectory() as d:
            x=np.arange(70)[None,:]
            base=np.zeros((80,70,3),np.uint8)+[182,131,116]
            base[:,31:36]-=[20,5,0]
            m=np.broadcast_to(np.where(abs(x-33)<=2,255,0),(80,70)).astype(np.uint8)
            Image.fromarray(base.astype(np.uint8)).save(Path(d)/'S999_R_A_RGB.tif')
            Image.fromarray(m).save(Path(d)/'S999_R_A_GT.tif')
            out=evaluate(Path(d))
            self.assertEqual(out['arms']['n'],1)
            self.assertGreater(out['arms']['full']['average_precision'],.5)
            self.assertEqual(len(out['sha256']),2)
            json.dumps(out,allow_nan=False)

    def test_localize(self):
        y,x = np.mgrid[:128,:96]
        x0 = 47. + 9. * np.sin(y / 23.)
        light = (1.+.001*y-.002*x)[...,None]
        clean = np.array([185.,138.,118.])*light
        shade = clean - np.exp(-.5*((x-x0)/2.4)**2)[...,None]*np.array([22.,5.,1.])
        rgb = np.round(shade).astype('uint8')
        active = features(rgb)
        self.assertGreater(active['vein_score'], 3*features(clean.astype('uint8'))['vein_score'])
        self.assertGreater(response(rgb)[abs(x-x0)<1].mean(), 4*response(rgb)[abs(x-x0)>10].mean())
        self.assertAlmostEqual(active['vein_score'], features(np.flip(rgb,0))['vein_score'],places=8)
        json.dumps(active, allow_nan=False)


if __name__=='__main__':
    unittest.main()
