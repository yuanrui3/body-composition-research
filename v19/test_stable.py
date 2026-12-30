"""Offline checks. No participant files."""
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import stable
import compare
import study19


class Pose:
    def __init__(self):
        self.det = SimpleNamespace(ambiguous=False)

    def infer(self,img):
        h,w = img.shape[:2]
        k = np.ones((33,4))
        k[11:13,:2] = [[126,40],[54,40]]
        k[23:25,:2] = [[116,160],[64,160]]
        k[:,1] += h-300
        return k, np.ones((h,w),np.float32), .94,.97


class TestStable(unittest.TestCase):
    def setUp(self):
        self.img = np.full((300,180,3),82,np.uint8)

    def test_borders(self):
        for level in (0,255):
            a = np.pad(self.img,((53,21),(11,9),(0,0)),constant_values=level)
            self.assertEqual(stable.content_box(a),(11,53,191,353))
        self.assertIsNone(stable.content_box(self.img*0))
        self.assertEqual(stable.content_box(self.img*0+1),(0,0,180,300))

    def test_margins_are_one_photo(self):
        pose = Pose()
        expected = stable.rgb18.crop(self.img,pose.infer(self.img))
        for pad in [0,10,95]:
            a = np.pad(self.img,((pad,0),(0,0),(0,0)))
            with patch.object(stable.rgb18,'embed',return_value=np.ones(1024)) as embed:
                e,reason,count = stable.feature(a,pose,None)
                self.assertEqual((reason,count),('ok',21))
                self.assertEqual(embed.call_count,1)
                np.testing.assert_allclose(embed.call_args.args[1],expected)
                self.assertEqual(stable.compare({},[e,None]),(None,'need_views'))

    def test_disagreement_and_ambiguity(self):
        pose = Pose()
        a,b = pose.infer(self.img),pose.infer(self.img)
        self.assertIsNone(stable.consensus([a]))
        b[0][:,0] += 80
        self.assertIsNone(stable.consensus([a,b]))
        pose.det.ambiguous = True
        self.assertEqual(stable.feature(self.img,pose,None)[1],'ambiguous')

    def test_repeated_photos(self):
        with TemporaryDirectory() as folder:
            a,b = [Path(folder)/f'{i}.png' for i in range(2)]
            Image.fromarray(self.img).save(a)
            Image.fromarray(np.pad(self.img,((40,0),(0,0),(0,0)))).save(b)
            with self.assertRaisesRegex(ValueError,'Repeated photo'):
                list(compare.images([a,b]))

    def test_landscape_and_native(self):
        img = np.full((300,400,3),90,np.uint8)
        pose = Pose()
        with patch.object(stable.rgb18,'embed',return_value=np.ones(1024)) as embed:
            hi = np.repeat(np.repeat(img,4,axis=0),4,axis=1)
            e,reason,n = stable.feature(img,pose,None,native=hi)
            self.assertEqual((reason,n),('ok',7))
            self.assertEqual(embed.call_args.args[1].shape,(1,3,224,224))
            self.assertEqual(e.shape,(1024,))
            with self.assertRaisesRegex(ValueError,'4x'):
                stable.feature(img,pose,None,native=img)

    def test_low_confidence_cannot_vote(self):
        pose = Pose()
        k,m,_,c = pose.infer(self.img)
        with patch.object(pose,'infer',return_value=(k,m,.64,c)):
            self.assertEqual(stable.feature(self.img,pose,None),(None,'few_poses',0))

    def test_matched_timestamps(self):
        bags = np.ones((2,3,3,1024))
        bags[0,0,2] = np.nan
        bags[1,1,1] = np.nan
        with patch.object(stable,'compare',side_effect=lambda w,a:(len(a),'')):
            np.testing.assert_equal(study19.scores(bags,[{},{}],'all'),np.ones((2,3)))
            np.testing.assert_equal(study19.scores(bags,[{},{}],'original'),[3,3])
            np.testing.assert_equal(study19.scores(bags,[{},{}],'independent'),[[3,3,2],[3,2,3]])

    def test_gates(self):
        w = dict(direction=np.ones(1024)/32, min_sim=.5)
        self.assertEqual(stable.compare(w,[-w['direction']]*2),(None,'appearance'))
        self.assertEqual(stable.compare(w,[None,None]),(None,'need_views'))
        self.assertEqual(stable.compare(w,[np.full(1024,np.nan)]*2),(None,'range'))


if __name__=='__main__':
    unittest.main()
