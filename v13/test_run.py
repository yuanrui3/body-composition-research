"""Integration guards for the v13 CLI and published aggregate evidence."""
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from PIL import Image
import numpy as np
from . import run, study
from .test_shape import example


class LocalChecks(TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name).resolve()
        self.paths=[]
        for i in range(3):
            p=self.root/f'{i}.png'
            Image.new('RGB',(960,540),(i*50,30,50)).save(p)
            self.paths.append(p)

    def test_mesh_private_new_file(self):
        d=np.tile([.65,.45],(9,1))
        path=self.root/'rerun_v13/model.obj'
        with patch.object(run,'ROOT',self.root):
            run.export(d,path)
            with self.assertRaises(FileExistsError):
                run.export(d,path)
            with self.assertRaises(ValueError):
                run.export(d,self.root/'wrong.obj')
            with self.assertRaises(ValueError):
                run.export(d,path.with_suffix('.txt'))
        rows=path.read_text().splitlines()
        self.assertEqual(sum(t.startswith('v ') for t in rows),578)
        self.assertEqual(sum(t.startswith('f ') for t in rows),1152)

    def test_grouping_research_and_duplicate(self):
        with self.assertRaises(ValueError):
            run.analyze(self.paths,same_session=False)
        with self.assertRaises(ValueError):
            run.analyze(self.paths,same_session=True,research=True)
        with self.assertRaises(ValueError):
            list(run.inputs(self.paths[:2]))
        miss=({'reason':'no_pose'},{'error':'no_pose'})
        with patch.object(run,'inspect',return_value=miss):
            out=run.analyze([self.paths[0]]*3,same_session=True,detector=object())
            self.assertEqual(out['reason'],'duplicate_or_reflection')
            out=run.analyze(self.paths,same_session=True,detector=object())
            self.assertFalse(out['v10_supported'])
            self.assertNotIn('v13_pct',out)

    def test_nonstudio_and_fallback(self):
        k=np.zeros((33,4))
        k[11,0]=.7
        with (patch.object(run,'inspect',return_value=({'reason':'pose_support'},{'joints':k})),
              patch.object(run.capture,'measure',return_value={'reasons':[]}),
              patch.object(run.infer10,'load',return_value={}),
              patch.object(run.infer10,'paired',return_value=(15.,16.,{})),
              patch.object(run,'load',return_value=None)):
            out=run.analyze(self.paths,same_session=True,detector=object())
            self.assertNotIn('v13_pct',out)
            out=run.analyze(self.paths,same_session=True,studio=True,research=True,detector=object())
            self.assertEqual(out['v13_pct'],out['v10_pct'])
            self.assertTrue(out['fallback_to_v10'])

    def test_valid_shape_success(self):
        d=np.tile([.63,.46],(9,1))
        k=np.zeros((33,4))
        k[11,0]=.7
        items=[(example(a,d),{'joints':k}) for a in (0,0,90)]
        with (patch.object(run,'inspect',side_effect=items),
              patch.object(run.capture,'measure',return_value={'reasons':[]}),
              patch.object(run.infer10,'load',return_value={}),
              patch.object(run.infer10,'paired',return_value=(20.,21.,{})),
              patch.object(run,'load',return_value=None),
              patch.object(run.ev,'apply',return_value=(21.3,True)) as evaluated):
            out=run.analyze(self.paths,same_session=True,studio=True,research=True,detector=object())
            np.testing.assert_allclose(evaluated.call_args.args[1],run.shape.features(d))
            self.assertTrue(out['shape_used'])
            self.assertEqual(out['v13_pct'],21.3)

    def test_bad_hash(self):
        (self.root/'weights.json').write_text('{}')
        (self.root/'study.json').write_text('{"weights_sha256":"corrupt"}')
        with self.assertRaises(ValueError):
            run.load(self.root)


class Results(TestCase):
    def test_matched_outcomes(self):
        model=run.load()
        self.assertEqual(model['n'],96)
        r=json.loads((study.OUT/'study.json').read_text())
        self.assertEqual(r['primary'],'variants/canonical/all_supported/women/change')
        for v in r['variants'].values():
            groups=v['all_supported']
            self.assertEqual([groups[k]['n'] for k in ('all','women','men')],[96,49,47])
            self.assertEqual(len(v['correction_training_counts']),5)
            self.assertEqual(v['shape_used']['all']['n']+sum(v['fallback_counts'].values()),96)
            for group in ('all','women','men'):
                row=groups[group]
                self.assertAlmostEqual(row['scores']['v13']['mae']-row['scores']['v10']['mae'],
                                       row['change']['mean'])
                self.assertEqual(sum(row['change'][k] for k in ('helped','hurt','unchanged')),row['n'])
        primary=r['variants']['canonical']['all_supported']['women']
        self.assertAlmostEqual(primary['scores']['v10']['mae'],3.48152,places=4)
        self.assertAlmostEqual(primary['scores']['v13']['mae'],3.66474,places=4)
        self.assertEqual(r['variants']['canonical']['shape_used']['women']['n'],42)

    def test_geometry_and_exclusions(self):
        g=json.loads((study.OUT/'geometry.json').read_text())
        self.assertEqual(sum(g['frames'].values()),3476)
        self.assertEqual(g['mesh_count'],106)
        self.assertLess(g['max_relative_mesh_error'],.002)
        self.assertEqual(g['held_side']['all_observed']['all']['n'],104)
        self.assertEqual(g['measurements']['coverage']['women']['common'],51)
        self.assertEqual(np.shape(g['median_diameters']),(9,2))

    def test_direct_comparisons(self):
        extra=json.loads((study.OUT/'followup.json').read_text())
        self.assertTrue(extra['exploratory'])
        self.assertFalse(extra['range_checks'])
        for groups in extra['vs_v10'].values():
            for group,n in [('women',49),('men',47),('all',96)]:
                self.assertEqual(groups[group]['n'],n)
                before,after=[groups[group]['scores'][m]['mae'] for m in ('v10','v13')]
                self.assertAlmostEqual(groups[group]['change']['mean'],after-before)
        self.assertAlmostEqual(extra['vs_v10']['joint']['women']['scores']['v13']['mae'],
                               3.7507,places=4)
