"""Synthetic paired-view tests. No participant files."""
from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
from PIL import Image

from . import run, pairs, study, acquire12
from .acquire12 import profile_extract


class Match(TestCase):
    def setUp(self):
        rng = np.random.default_rng(783)
        self.y = rng.uniform(10.,35.,50)
        self.f = np.arange(50)%5
        self.x = rng.uniform(.08,.3,(50,4,6))

    def test_match(self):
        a,b = self.x[:2]
        same = pairs.sample(a,b,3)
        self.assertEqual(same['front_side'].shape, (32,12))
        np.testing.assert_array_equal(same['front_side'][:,:6], same['one_front'])
        np.testing.assert_array_equal(same['front_side'][:,6:], same['side'])
        self.assertTrue((same['two_front_concat'][:,:6]!=same['two_front_concat'][:,6:]).all())
        for k,v in pairs.sample(a,b,3).items():
            np.testing.assert_array_equal(v, same[k])
        f = pairs.sample(a,b,3,True)
        np.testing.assert_array_equal(f['front_side'][0], np.r_[a[0],b[0]])
        with self.assertRaises(ValueError):
            pairs.sample(a[:1],b,0)

    def test_held_out_label_and_scaling(self):
        # A held-out change cannot affect the fit for any member of that fold.
        base, ok = pairs.cv(self.x,self.y,self.f)
        mod = self.y.copy()
        mod[self.f==2] = 60.
        x = self.x.copy()
        x[2,0] = 10
        changed, flags = pairs.cv(x,mod,self.f)
        np.testing.assert_allclose(base[7], changed[7])
        np.testing.assert_array_equal(ok[7],flags[7])
        self.assertFalse(flags[2,0])
        with self.assertRaises(ValueError):
            pairs.cv(x,self.y,self.f%4)

    def test_consistency(self):
        actual, _ = pairs.cv(self.x,self.y,self.f)
        np.testing.assert_allclose(actual,profile_extract.gait.predict(self.x,self.x,self.y,self.f))
        doubled,_ = pairs.cv(np.repeat(self.x,2,axis=1),self.y,self.f)
        np.testing.assert_allclose(actual, doubled[:,::2])
        for x in (self.x*float('nan'),self.x[:1]):
            with self.assertRaises(ValueError):
                pairs.fit(x,self.y)

    def test_mean_absolute_errors_per_adult(self):
        a = np.tile([-3.,3.],(40,1))
        a[:20,0] = -9.
        keep = np.ones_like(a, bool)
        keep[:20,0] = False
        out = pairs.summarize(dict(a=a,b=np.ones_like(a)),np.arange(40)%2,[('a','b')],keep)
        self.assertEqual(out['all']['scores']['a']['mae'],3.)
        self.assertEqual(out['all']['change']['a_minus_b']['mean'],2.)
        self.assertEqual(out['all']['draws'],60)
        self.assertEqual(out['women']['n'],20)
        self.assertEqual(out['men']['n'],20)

    def test_orientation_and_aggregation(self):
        self.assertEqual(profile_extract.orientation(.72,.40),'front')
        self.assertEqual(profile_extract.orientation(-.72,-.40),'other_view')
        self.assertEqual(profile_extract.orientation(-.1,-.07),'side')
        self.assertEqual(profile_extract.orientation(.65,.05),'other_view')
        rows = [dict(view='other_view'),dict(view='duplicate'),
                dict(view='front', widths=[.22]*6),dict(view='side',widths=[.15]*6)]
        a,b = pairs.profiles(rows)
        self.assertEqual((len(a),len(b)),(1,1))
        np.testing.assert_allclose(pairs.pooled(a,b)['ellipse'], np.pi*.22*.15/4)
        with self.assertRaises(ValueError):
            pairs.pooled(a,[])

    def test_held_side_and_resampling(self):
        views = [(r[:2],r[2:]) for r in self.x]
        panel = pairs.reserved(views,np.arange(50)%2)['all']
        expected = np.abs(self.x[:,2]-self.x[:,3]).mean()*100
        self.assertAlmostEqual(panel['scores']['copy_side']['mae'],expected)
        x = {'front_side':self.x,'two_front':self.x.copy()}
        self.assertEqual(pairs.refit_interval(x,self.y,self.f,4)['ci95'],[0.,0.])

    def test_clear_failures(self):
        with self.assertRaises(ValueError):
            acquire12.validate([])
        with self.assertRaises(ValueError):
            pairs.profiles([dict(view='side',widths=[.1]*5)])
        with self.assertRaises(ValueError):
            pairs.apply(pairs.fit(self.x,self.y),np.zeros(7))


class Local(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.paths = []
        for i in range(2):
            p = Path(self.tmp.name)/f'{i}.png'
            Image.new('RGB',(960,540),(i*100,0,0)).save(p)
            self.paths.append(p)

    def check(self,**kw):
        return run.analyze(self.paths[:1],self.paths[1:],same_session=True,detector=object(),**kw)

    def test_ambiguous_pair(self):
        mirror = np.arange(6,dtype=np.uint8).reshape(1,2,3)
        seen = set()
        self.assertFalse(run.seen_before(seen,mirror))
        self.assertTrue(run.seen_before(seen,mirror[:,::-1]))
        with patch.object(profile_extract,'measure',return_value=('front',np.ones(6))):
            self.assertEqual(self.check()['reason'],'view_mismatch_or_unusable')
            out=run.analyze(self.paths[:1],self.paths[:1],same_session=True,detector=object())
            self.assertEqual(out['reason'],'duplicate_or_reflection')
        with self.assertRaises(ValueError):
            self.check(research=True)
        with self.assertRaises(ValueError):
            run.analyze(self.paths[:1],self.paths[1:],same_session=False)
        with self.assertRaises(ValueError):
            self.check(mode='session')

    def test_disclosure(self):
        with (patch.object(profile_extract,'measure',side_effect=[
                ('front',np.ones(6)),('side',np.ones(6))]*3),
              patch.object(run,'load',return_value={}),
              patch.object(run,'pair_scores',side_effect=[(11.,12.),(11.,12.),None])):
            self.assertNotIn('front_side_pct',self.check())
            self.assertEqual(self.check(research=True,studio=True)['front_side_pct'],12.)
            self.assertEqual(self.check()['reason'],'outside_paired_support')

    def test_tamper(self):
        root = Path(self.tmp.name)
        (root/'weights.json').write_text('{}')
        (root/'study.json').write_text('{"weights_sha256": "0"}')
        with self.assertRaises(ValueError):
            run.load(root)

    def test_compare_equal_budget(self):
        path = Path(self.tmp.name)/'side.png'
        Image.new('RGB',(960,540),(0,44,0)).save(path)
        w = run.load()
        m = w['models']['pair']
        a = np.array(m['front_side']['center'][:6])
        b = 2*np.array(m['two_front']['center']) - a
        c = np.array(m['front_side']['center'][6:])
        with patch.object(profile_extract,'measure',side_effect=[
                ('front',a),('front',b),('side',c)]):
            out = run.analyze(self.paths,[path],same_session=True,mode='compare',
                              research=True,studio=True,detector=object())
        self.assertEqual(out['front_only_count'],2)
        self.assertEqual(out['combined_front_input'],1)
        self.assertEqual(out['front_only_pct'],round(m['two_front']['intercept'],2))
        self.assertEqual(out['front_side_pct'],round(m['front_side']['intercept'],2))
        self.assertIsNone(run.pair_scores(a,c,w,np.ones(6)))
        with self.assertRaises(ValueError):
            self.check(mode='compare')


class Aggregate(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((study.OUT/'study.json').read_text())
        cls.weights = run.load()

    def test_primary_and_coverage(self):
        r = self.report
        study.verify(r)
        self.assertEqual(sum(r['folds']), r['adults'])
        self.assertEqual(sum(r['qc'].values()),3476)
        self.assertEqual([r['qc']['side'],r['qc']['front']],[754,1201])
        all_rows=r['random']['untrimmed']
        self.assertEqual(all_rows['all']['n'],106)
        self.assertEqual(all_rows['all']['draws'],106*pairs.DRAWS)
        self.assertEqual(r['v10']['all_supported']['all']['n'],96)
        self.assertEqual(r['v10']['side_used']['all']['n'],85)
        self.assertEqual(r['held_side_geometry']['all']['n'],105)
        self.assertEqual(r['random']['refit']['refits'],1000)
        self.assertLess(r['random']['refit']['ci95'][0],0)
        self.assertGreater(r['random']['refit']['ci95'][1],0)
        for key in ['random','first','arm_separated','pooled']:
            all_rows = r[key]['untrimmed']
            self.assertEqual(all_rows['all']['n'],all_rows['women']['n']+all_rows['men']['n'])
            for row in all_rows.values():
                for comparison, change in row['change'].items():
                    a,b = comparison.split('_minus_')
                    self.assertAlmostEqual(change['mean'],row['scores'][a]['mae']-row['scores'][b]['mae'])
                    self.assertEqual(change['hurt']+change['helped']+change['tied'],row['n'])
            self.assertLessEqual(r[key]['common_support']['all']['draws'], all_rows['all']['draws'])

    def test_research_guard(self):
        x = np.array(self.weights['models']['pair']['front_side']['center'])
        self.assertIsNotNone(run.pair_scores(x[:6],x[6:],self.weights))
        self.assertIsNone(run.pair_scores(x[:6],np.full(6,.98),self.weights))
        self.assertIsNone(run.pair_scores(np.full(6,.98),x[6:],self.weights))

    def test_distinct_studies(self):
        d = json.loads((study.OUT/'field.json').read_text())
        self.assertFalse(d['body_fat_reference'])
        self.assertLessEqual(d['in_range_pairs'],d['geometry_pairs'])
        self.assertLessEqual(d['geometry_pairs'],d['offered_pairs'])
        followup = json.loads((study.OUT/'followup.json').read_text())
        self.assertIs(followup['post_hoc'],True)
        self.assertEqual(followup['all_frames']['untrimmed']['all']['scores']['ellipse'],
                         self.report['pooled']['untrimmed']['all']['scores']['ellipse'])
        self.assertEqual(followup['two_images']['untrimmed']['all']['scores']['two_front'],
                         self.report['random']['untrimmed']['all']['scores']['two_front'])
