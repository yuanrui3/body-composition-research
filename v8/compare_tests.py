"""Offline safeguards for the v8 multi-photo study using synthetic views."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import compare
import hybrid


class SessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = compare.load()
        old = cls.models[0][1]
        x = old['center'][:12]
        contour = (old['contour_low']+old['contour_high'])/2
        cls.views = [dict(technical=.8+i*.1, passed_sizes=5, reasons=[], portrait=x+i*.01,
                          contour=contour+i*.01,pose=[.7,i*.01,0,0,0]) for i in (-1,1)]

    def test_two_views_order_and_framing(self):
        result = compare.session(self.views,self.models,'crop')
        self.assertEqual(result,compare.session(self.views[::-1],self.models,'crop'))
        self.assertEqual(result['status'],'research_only')
        self.assertEqual(result['reasons'],[])
        alt = compare.session(self.views,self.models,'full')
        for key in ('v7','joint'):
            self.assertTrue(0 < result[key+'_pct'] < 100)
            self.assertEqual(result[key+'_pct'],alt[key+'_pct'])
            self.assertNotEqual(result[key+'_calibrated_pct'],alt[key+'_calibrated_pct'])
        self.assertFalse(any('interval' in key for key in result))

    def test_session_rejection_and_numerical_support(self):
        for reason in ('multiple_people','duplicate_input'):
            r = compare.session(self.views+[dict(reasons=[reason])],self.models,'crop')
            self.assertEqual(r,dict(status='withheld',reasons=[reason]))
        bad = dict(self.views[0],portrait=np.zeros(12))
        r = compare.session([bad,self.views[1]],self.models,'crop')
        self.assertEqual(r['status'],'withheld')
        self.assertEqual(r['excluded'][0]['input'],1)
        self.assertNotIn('v7_pct',r)
        r = compare.session([bad]+self.views,self.models,'crop')
        self.assertEqual(r['used_inputs'],[2,3])

    def test_bounds_apply_before_and_after_calibration(self):
        m = deepcopy(self.models)
        m[2]['correction']['crop']['v7']['target_mean'] = 120.
        m[2]['joint']['low'][-1] = 1.
        r = compare.session(self.views,m,'crop')
        self.assertIsNotNone(r['v7_pct'])
        self.assertIsNone(r['v7_calibrated_pct'])
        self.assertIsNone(r['joint_pct'])
        self.assertIsNone(r['joint_calibrated_pct'])
        self.assertIn('outside_joint_support',r['reasons'])
        m = deepcopy(self.models)
        m[2]['correction']['crop']['joint']['target_mean'] = -100.
        r = compare.session(self.views,m,'full')
        self.assertIsNotNone(r['joint_calibrated_pct'])
        r = compare.session(self.views,m,'crop')
        self.assertIsNotNone(r['joint_pct'])
        self.assertIsNone(r['joint_calibrated_pct'])

    def test_quality_default_requires_explicit_opt_in_and_unique_images(self):
        with TemporaryDirectory() as tmp, patch.object(compare.views,'measure',return_value=self.views[0]):
            paths = [Path(tmp)/f'{i}.png' for i in range(2)]
            for p in paths:
                Image.new('RGB',(24,30),'blue').save(p)
            with patch.object(compare,'load',side_effect=AssertionError):
                check = compare.analyze(paths, detector=object())
                self.assertEqual(check['status'],'quality_check_only')
                self.assertNotIn('_pct',json.dumps(check))
                for kwargs in [dict(same_session=True),dict(framing='crop')]:
                    with self.assertRaises(ValueError):
                        compare.analyze(paths,research=True,detector=object(),**kwargs)
            result = compare.analyze(paths,research=True,same_session=True,framing='crop',
                                     detector=object())
            self.assertEqual(result['status'],'withheld')
            self.assertEqual(result['reasons'],['duplicate_input'])
            self.assertNotIn('_pct',json.dumps(result))
            self.assertNotIn(str(tmp),json.dumps(result))

    def test_mismatched_model_or_missing_evidence(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            weights = d/'joint_weights.json'
            report = d/'experiment.json'
            for p in (weights,report):
                p.write_bytes((compare.RESULTS/p.name).read_bytes())
            self.assertEqual(compare.load(d)[2]['schema'],'v8-joint-1')
            weights.write_bytes(weights.read_bytes()+b' ')
            with self.assertRaises(ValueError):
                compare.load(d)
            data = json.loads(report.read_text())
            data['joint_sha256'] = hybrid.digest(weights)
            data['crop']['joint_supported']['delta']['joint_cal-training_mean']['ci95'][1] = 0.
            report.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                compare.load(d)


if __name__ == '__main__':
    unittest.main()
