"""Synthetic cases only, never read real photos, models or reference records."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import external as ext


class SessionIntegrationTests(unittest.TestCase):
    def test_session_abstention_with_unmeasurable_views(self):
        import predict
        old = (None, dict(low=[0]*6, high=[2]*6), None)
        bundle = ((old, None, None), None, None)
        rows = [dict(reasons=['no_pose'], portrait=None, contour=None, passed_sizes=0,
                     partial=[None]*6) for _ in range(2)]
        with (patch.object(predict, 'load', return_value=bundle) as load,
              patch.object(predict.bands, 'joint', side_effect=AssertionError)):
            score = ext._scorer()
            for framing in ('crop', 'full'):
                output = ext._scores(dict(rows=rows, framing=framing), score)
                self.assertEqual(output, (None, None, 0, 'neither'))
            load.assert_called_once()


class ExternalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.images = self.root/'images.csv'
        self.references = self.root/'references.csv'
        self.im = ['Private01,v1,2025-06-10,crop,a.png', 'Private01,v1,2025-06-10,crop,b.png']
        self.ref = ['Private01,v1,2025-06-10,DXA,unit_a,33.7,yes,yes,yes']
        self.write()
        self.source = np.arange(8*6*3, dtype=np.uint8).reshape((8,6,3))
        for i, name in enumerate('abcde'):
            Image.fromarray(self.source+i).save(self.root/(name+'.png'))
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.detector = stack.enter_context(patch.object(ext.media,'make_pose',return_value=object()))
        self.measure = stack.enter_context(patch.object(ext.regions,'measure',return_value=dict(reasons=[])))
        self.score = Mock(return_value=dict(baseline=22.5,candidate=23.75,reason='',added_views=0))
        self.scorer = stack.enter_context(patch.object(ext,'_scorer',return_value=self.score))

    def write(self):
        self.images.write_text('\n'.join([ext.IMAGES]+self.im)+'\n')
        self.references.write_text('\n'.join([ext.REFERENCES]+self.ref)+'\n')

    def run_study(self, **kwargs):
        return ext.evaluate(self.images,self.references,confirmed=True,**kwargs)

    def test_blind_lock_and_aggregate_only(self):
        lock = ext.freeze(self.images)
        self.detector.assert_not_called()
        report = self.run_study(expected=lock['selection_sha256'])
        self.score.assert_called_once_with([dict(reasons=[])]*2,'crop')
        self.assertTrue(report['checked_against_freeze'])
        self.assertEqual(report['strata'][0]['paired'],dict(people=1,visits=1,status='coverage_only'))
        for private in ('Private01','private01','a.png',str(self.root),'33.7','22.5','23.75','2025-06'):
            self.assertNotIn(private,json.dumps(report))
        self.ref[0]=self.ref[0].replace('33.7','44')
        self.write()
        self.assertEqual(report,self.run_study(expected=lock['selection_sha256']))
        Image.fromarray(self.source+44).save(self.root/'a.png')
        with self.assertRaises(ext.Invalid):
            self.run_study(expected=lock['selection_sha256'])
        self.assertEqual(self.score.call_count,2)

    def test_verification_failures_before_decoding(self):
        with self.assertRaises(ext.Invalid):
            ext.evaluate(self.images,self.references)
        original=self.ref[0]
        for bad in ('p2,v1','Private01,v2','Private01,v1'):
            self.ref=[original.replace('Private01,v1',bad)]
            if bad=='Private01,v1':
                self.ref *= 2
            self.write()
            with self.assertRaises(ext.Invalid):
                self.run_study()
        for old,new in [('06-10','06-11'),('06-10','06'),('DXA','VISUAL'),('33.7','NaN'),
                        ('33.7','100'),('33.7','0'),('33.7',''),('yes,yes,yes','no,yes,yes'),
                        ('yes,yes,yes','yes,no,yes'),('yes,yes,yes','yes,yes,no')]:
            self.ref=[original.replace(old,new)]
            self.write()
            with self.assertRaises(ext.Invalid):
                self.run_study()
        self.detector.assert_not_called()

    def test_selection_errors(self):
        before=self.im[0]
        for old,new in [('crop','full'), ('06-10','06-11'),('a.png','b.png'),
                        ('a.png','../outside.png'),('a.png','https://example.net/p.jpg')]:
            self.im[0]=before.replace(old,new)
            self.write()
            with self.assertRaises(ext.Invalid):
                self.run_study()
        for missing in ('Private02,v1','Private01,v2'):
            self.im[0]=before.replace('Private01,v1',missing)
            self.write()
            with self.assertRaises(ext.Invalid):
                self.run_study()
        self.detector.assert_not_called()

    def test_duplicate_decoded_pixels_across_people_and_horizontal_flip(self):
        self.im.append('p02,v2,2025-07-09,full,x.bmp')
        self.ref.append('p02,v2,2025-07-09,BIA,unit_b,27,yes,yes,yes')
        self.write()
        for content in (self.source,self.source[:,::-1]):
            Image.fromarray(content).save(self.root/'x.bmp')
            with self.assertRaisesRegex(ext.Invalid,'decoded'):
                self.run_study()
        self.score.assert_not_called()

    def test_rejections_and_method_separation(self):
        self.im.extend(['Private01,v2,2025-08-10,crop,c.png','p02,v1,2025-06-12,full,d.png',
                        'p02,v1,2025-06-12,full,e.png'])
        self.ref.extend(['Private01,v2,2025-08-10,DXA,unit_a,25,yes,yes,yes',
                         'p02,v1,2025-06-12,BIA,unit_b,32,yes,yes,yes'])
        self.write()
        self.measure.side_effect=[dict(reasons=[])]*4+[dict(reasons=['multiple_people'])]
        out=self.run_study()
        self.assertEqual((out['people'],out['visits']), (2,3))
        self.assertEqual(len(out['strata']),2)
        bia,dxa = out['strata']
        self.assertEqual(bia['counts']['ambiguous'],1)
        self.assertEqual((dxa['counts']['singleton'], dxa['counts']['paired']), (1,1))
        self.assertEqual((dxa['people'],dxa['visits']), (1,2))
        self.score.assert_called_once()
        self.scorer.assert_called_once()

    def test_unmatched_abstentions(self):
        for b,c,key in [(None,None,'neither'),(19.,None,'baseline_only'),(None,20.,'candidate_only')]:
            self.score.return_value=dict(baseline=b,candidate=c,added_views=0,reason='withheld')
            panel=self.run_study()['strata'][0]
            self.assertEqual(panel['counts'][key],1)
            self.assertEqual(panel['paired']['people'],0)
        self.score.return_value=dict(baseline=22,candidate=float('inf'),added_views=1)
        with self.assertRaises(ext.Invalid):
            self.run_study()
        self.score.return_value=dict(baseline=22,candidate=None,added_views=0,reason='insufficient_validation')
        self.assertEqual(self.run_study()['strata'][0]['counts']['candidate_validation_withheld'],1)

    def test_unchanged_fallback_separate_from_cases_with_added_bands(self):
        self.im.extend(['p02,v2,2025-08-10,crop,c.png','p02,v2,2025-08-10,crop,d.png',
                        'p02,v2,2025-08-10,crop,e.png'])
        self.ref.append('p02,v2,2025-08-10,DXA,unit_a,25,yes,yes,yes')
        self.write()
        self.score.side_effect = [dict(baseline=22.,candidate=22.,added_views=0),
                                  dict(baseline=24.,candidate=23.,added_views=1)]
        panel = self.run_study()['strata'][0]
        self.assertEqual(panel['paired']['people'],2)
        self.assertEqual(panel['paired_supplemented']['people'],1)
        self.assertEqual(panel['counts']['visits_with_auxiliary'],1)

    def test_paired_errors_and_bootstrap_are_by_person(self):
        n = ext.fusion.MIN_N
        data = [(str(i),20.,dict(baseline=22.,candidate=19.)) for i in range(n)]
        data += [('0',20.,dict(baseline=18.,candidate=25.)),
                 ('0',20.,dict(baseline=30.,candidate=None))]
        result = ext._errors(data,['baseline','candidate'])
        self.assertEqual((result['people'], result['visits']),(n,n+1))
        self.assertEqual(result['baseline']['mae'],2.)
        self.assertAlmostEqual(result['baseline']['bias'],2.-2/n)
        self.assertAlmostEqual(result['candidate']['mae'],1.+2/n)
        self.assertAlmostEqual(result['candidate']['bias'],-1.+3/n)
        self.assertAlmostEqual(result['candidate_minus_baseline_mae']['mean'],-1.+2/n)
        self.assertEqual(result['candidate_minus_baseline_mae']['better'],n-1)
        self.assertEqual(result['candidate_minus_baseline_mae']['worse'],1)
        self.assertEqual(ext._errors(data,['baseline'])['visits'],n+2)
        one = ext._errors(data[:1]*100,['candidate'])
        self.assertEqual(one['status'],'coverage_only')

    def test_cli_and_failure_privacy(self):
        capture=io.StringIO()
        with contextlib.redirect_stdout(capture):
            status=ext.main([str(self.images),'--freeze'])
        self.assertEqual(status,0)
        self.assertEqual(json.loads(capture.getvalue())['images'],2)
        self.images.unlink()
        capture=io.StringIO()
        with contextlib.redirect_stdout(capture):
            status=ext.main([str(self.images),str(self.references),'--confirm-paired'])
        self.assertEqual(status,2)
        self.assertNotIn(str(self.root),capture.getvalue())
        self.assertEqual(json.loads(capture.getvalue())['status'],'withheld')


if __name__ == '__main__':
    unittest.main()
