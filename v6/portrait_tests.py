"""No private images or measurements are required for these checks."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import field
import portrait
import portrait_study as study
import predict


def sample(scale=1.):
    return dict(accepted=True, reasons=[], passed=5,
                scales=[dict(w=[v*scale for v in (.85, .86, .91, .97, 1.02, 1.06)],
                             s=.67, o=.91, q=.93) for _ in field.SCALES])


class PortraitTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.a, self.b = root/'confidentialA.png', root/'confidentialB.png'
        for i,p in enumerate([self.a,self.b], 1):
            Image.new('RGB', (96, 128), (i,0,0)).save(p)
        measured = patch.object(portrait, 'measure', side_effect=lambda rgb, pose:
                                sample(1 if rgb[0,0,0] == 1 else 1.03))
        self.measure = measured.start()
        self.addCleanup(measured.stop)

    def run_pair(self, paths, **opts):
        return portrait.compare(paths, research=True, pose=object(), **opts)

    def test_scale_cancellation_and_missing_shoulder(self):
        r = sample()
        a = portrait.design(r)
        v = sample(.9)
        for m in v['scales']:
            m['s'] /= .9
        np.testing.assert_allclose(a, portrait.design(v))
        v['scales'][0]['o'] = 1.1
        self.assertIsNone(portrait.design(v))
        for m in v['scales'][:3]:
            m['o'] = None
        self.assertIsNone(portrait.design(v))
        self.assertIsNone(portrait.design(dict(accepted=False)))

    def test_score_is_independent_and_order_does_not_matter(self):
        a, b = [self.run_pair([p])['outputs'][0]['experimental_bia_pct'] for p in [self.a, self.b]]
        self.assertNotEqual(a, b)
        for paths, expected in [([self.a,self.b],[a,b]), ([self.b,self.a],[b,a])]:
            pair = self.run_pair(paths)
            self.assertFalse(pair['field_validated'])
            self.assertEqual([v['experimental_bia_pct'] for v in pair['outputs']], expected)
            gap = pair['comparison']['gap_pp']
            self.assertAlmostEqual(gap, abs(a-b), delta=.011)
            self.assertEqual(pair['comparison']['within_tolerance'], gap <= 1.)
            self.assertNotIn('confidential', json.dumps(pair, allow_nan=False))

    def test_duplicate_pixels_rejected_and_no_silent_opt_in(self):
        self.assertNotIn('outputs', portrait.compare([self.a,self.b], pose=object()))
        self.b.write_bytes(self.a.read_bytes())
        self.assertEqual(self.run_pair([self.a,self.b])['reasons'], ['duplicate_input'])

    def test_no_score_for_rejection_or_unsupported_input(self):
        for bad in [dict(accepted=False, passed=0, reasons=['multiple_people']),sample(1.7)]:
            self.measure.side_effect = [sample(), bad]
            result = self.run_pair([self.a,self.b])
            self.assertEqual(result['status'], 'withheld')
            self.assertNotIn('outputs', result)
            self.assertNotIn('comparison', result)

    def test_parameters_provenance_and_output_limits(self):
        file = self.a.with_suffix('.json')
        for update in [dict(field_validated=True),dict(research_only=False),dict(fields=[]),
                       dict(scale=[0]*12),dict(coef=[float('nan')]*12),dict(validation={})]:
            m = json.loads(portrait.WEIGHTS.read_text())
            file.write_text(json.dumps(dict(m,**update)))
            self.assertEqual(self.run_pair([self.a], weights_path=file)['reasons'], ['incompatible_weights'])
        with patch.object(portrait.fusion,'apply',return_value=99.):
            self.assertEqual(self.run_pair([self.a])['reasons'], ['outside_reference_range'])

    def test_cli_and_details(self):
        stream = io.StringIO()
        with patch.object(portrait.media, 'make_pose', return_value=object()), redirect_stdout(stream):
            code = predict.main(['--research','--portrait-study',str(self.a),str(self.b),'--details'])
        self.assertEqual(code,0)
        r = json.loads(stream.getvalue())
        self.assertEqual(r['status'],'research_only')
        self.assertEqual(len(r['inputs'][0]['features']),12)
        self.assertNotIn('confidential',stream.getvalue())


class ValidationTests(unittest.TestCase):
    def test_participant_weight_and_no_label_leakage(self):
        rng = np.random.default_rng(803)
        x = rng.uniform(.5,.9,(90,18))
        y = rng.uniform(12,29,50)
        people = np.arange(90) % 45
        quality = rng.uniform(.75,1.,90)
        a = study.fit(x, y, people, np.ones(len(x)))
        choice = study.choose(x, y, people, quality)
        y[45:] += 15
        other = study.choose(x, y, people, quality)
        np.testing.assert_array_equal(choice[0], other[0])
        self.assertEqual(choice[1], other[1])
        ix = np.repeat(np.arange(len(x)),1+people%3)
        b = study.fit(x[ix], y, people[ix], np.ones(len(ix)))
        for key in ('coef','center','scale','intercept','low','high','reference_range'):
            np.testing.assert_allclose(a[key], b[key], atol=1e-12)

    def test_one_vote_per_participant_and_only_close_pairs(self):
        idx = np.array([0]*2+[1]*5+[2]*3)
        ids = np.concatenate([idx+3*j for j in range(20)])
        p = np.tile([20.,21.,26.,26.,26.,26.,26.,20.,22.,24.],20)
        r = study.close_pairs(ids,p,np.full(60,20.))
        self.assertEqual((r['people'], r['pairs'], r['both_missed_by_five_count']),(40,220,200))
        self.assertAlmostEqual(r['both_missed_by_five_fraction']['mean'],.5)

    def test_report_matches_released_model(self):
        w = portrait.load(portrait.WEIGHTS)
        r = json.loads((portrait.WEIGHTS.parent/'portrait_study.json').read_text())
        self.assertEqual(sum(r['folds']),w['n'])
        self.assertEqual(sum(r['coverage'][k]['usable'] for k in ('full','crop')), w['views'])
        self.assertAlmostEqual(r['original_best_mae'],3.7287540115)
        for choice in r['selected_in_inner_folds']:
            self.assertEqual(choice,dict(anchors=list(portrait.ANCHORS),quality_power=0))
        selected = r['results']['crop_selected']['accepted']
        self.assertEqual(selected['n'],w['validation']['n'])
        self.assertEqual(selected['models']['portrait']['mae'],w['validation']['mae_pp'])
        self.assertLess(selected['comparisons']['photo']['delta_mae']['ci95'][1],0)
        repeats = r['results']['crop_repeated']['accepted']
        self.assertLess(repeats['comparisons']['photo']['delta_gap']['ci95'][1],0)
        for group in r['results'].values():
            self.assertLessEqual(group['common_support']['n'],group['accepted']['n'])
            for row in group.values():
                self.assertEqual(row['n'],sum(row['folds']))
                self.assertLessEqual(row['models']['portrait']['supported_views'],row['views'])


if __name__ == '__main__':
    unittest.main()
