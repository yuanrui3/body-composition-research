"""Synthetic tests for multi-photo research, with no participant data."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import angles
import angles_study as study
from anatomy_tests import scene
import media
import portrait
import predict


class OutlineTests(unittest.TestCase):
    def test_arm_intersection_and_frontal_gate(self):
        view = scene(gap=8)
        view['joints'][13, :2] = [.4, .18]
        row = angles.extract([view]*5)
        self.assertIn('raised_arm', row['original_reasons'])
        self.assertIsNone(row['original'])
        np.testing.assert_allclose(row['lower'][:6], .6, atol=.01)
        view['joints'][15, :2] = [.1, .85]
        self.assertEqual(angles.single(view)[1], 'arm_crossing')
        view['joints'][11, 0] = .12
        self.assertEqual(angles.single(view)[1], 'not_frontal')

    def test_no_contrast_padding_or_duplicate_evidence(self):
        view = scene(gap=8)
        view['mask'][:, media.MID+48:] = -255
        self.assertIsNone(angles.outline(view))
        view = scene(gap=8)
        view['rgb'][:] = 23
        self.assertIsNone(angles.outline(view))
        self.assertIsNone(angles.extract([dict(error='no_pose')]+[scene()]*4)['lower'])
        self.assertEqual(angles.extract([scene()]*4+[dict(error='multiple_people')])['reasons'],
                         ['multiple_people'])

    def test_touching_limbs_change_exterior_and_block_unstable_consensus(self):
        joined, separate = scene(), scene(gap=8)
        self.assertGreater(angles.outline(joined).mean()-angles.outline(separate).mean(), .35)
        self.assertEqual(angles.extract([joined]*3+[separate]*2)['reasons'], ['unsteady_outline'])


class ViewTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.paths = [Path(tmp.name)/f'private{i}.png' for i in range(5)]
        for i, path in enumerate(self.paths):
            Image.new('RGB', (45, 55), (i, 0, 0)).save(path)
        self.first = portrait.load(portrait.WEIGHTS)
        self.second = angles.load_lower(angles.WEIGHTS)

        def fake(rgb, pose):
            i = int(rgb[0, 0, 0])
            return dict(original=(self.first['center']*(1+.01*i)).tolist() if i < 2 else None,
                        lower=self.second['center'].tolist() if i <= 2 else None,
                        reasons=[] if i <= 2 else ['multiple_people' if i == 4 else 'not_frontal'],
                        original_reasons=[] if i < 2 else ['raised_arm'], portrait_sizes=4, passed_sizes=3)
        measured = patch.object(angles, 'measure', side_effect=fake)
        measured.start()
        self.addCleanup(measured.stop)

    def check_visit(self, paths):
        return angles.analyze_many(paths, research=True, pose=object(), same_session=True)

    def test_no_implicit_research_or_pooling(self):
        diagnostics = angles.analyze_many(self.paths[:3], pose=object(), same_session=True)
        self.assertNotIn('bia_pct', json.dumps(diagnostics))
        batch = angles.analyze_many(self.paths[:4], pose=object(), research=True)
        self.assertNotIn('session', batch)
        self.assertNotIn('private', json.dumps(batch, allow_nan=False))
        self.assertEqual(batch['inputs'][2]['method'], 'lower')
        self.assertNotIn('experimental_bia_pct', batch['inputs'][3])
        self.assertFalse(batch['field_validated'])

    def test_session_uses_only_supported_independent_portraits(self):
        paths = self.paths[:4]
        original = self.check_visit(paths)
        self.assertEqual(original['session']['used_inputs'], [1, 2])
        self.assertFalse(original['session']['absolute_calibration'])
        pair = self.check_visit(paths[:2])
        self.assertEqual(pair['session'], original['session'])
        reverse = self.check_visit(paths[::-1])
        self.assertEqual(reverse['session']['used_inputs'], [3, 4])
        for k in ('portrait_mean_bia_pct', 'spread_pp', 'largest_change_on_removal_pp'):
            self.assertEqual(pair['session'][k], reverse['session'][k])
        for path, row in zip(paths, original['inputs']):
            alone = angles.analyze(path, pose=object(), research=True)
            self.assertEqual(alone.get('experimental_bia_pct'), row.get('experimental_bia_pct'))
        self.assertEqual(self.check_visit(paths[1:])['session']['status'], 'withheld')

    def test_session_veto_on_multiple_people_or_duplicate_pixels(self):
        self.assertEqual(self.check_visit(self.paths)['session']['reasons'], ['multiple_people'])
        Image.new('RGB', (45, 55), (0, 0, 0)).save(self.paths[2], compress_level=0)
        trial = self.check_visit(self.paths[:3])
        self.assertEqual(trial['session']['reasons'], ['duplicate_input'])
        self.assertNotIn('portrait_mean_bia_pct', trial['session'])

    def test_unsupported_portrait_never_retries_lower(self):
        with patch.object(angles.fusion, 'apply', return_value=150.) as apply:
            r = angles.analyze(self.paths[0], pose=object(), research=True)
        self.assertEqual(apply.call_count, 1)
        self.assertEqual(r['reasons'], ['outside_reference_range'])
        with patch.object(angles, 'WEIGHTS', portrait.WEIGHTS):
            r = angles.analyze(self.paths[2], pose=object(), research=True)
        self.assertEqual(r['reasons'], ['incompatible_weights'])

    def test_cli_requires_explicit_grouping(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            predict.main(['--same-session', *map(str, self.paths[:2])])
        out = StringIO()
        with patch.object(media, 'make_pose', return_value=object()), redirect_stdout(out):
            result = predict.main(['--view-study', '--same-session', '--research',
                                   *map(str, self.paths[:3])])
        self.assertEqual(result, 0)
        self.assertEqual(json.loads(out.getvalue())['session']['used_inputs'], [1, 2])



class StudyTests(unittest.TestCase):
    def test_label_cannot_influence_own_fold(self):
        people = np.repeat(np.arange(15), 2)
        x = np.random.default_rng(19).normal(size=(len(people), 6))
        y = np.arange(15, dtype=float)+10
        before = study.predictions(x, people, y, people >= 0)
        y[4] = 91
        after = study.predictions(x, people, y, people >= 0)
        for a, b in zip(before[:3], after[:3]):
            np.testing.assert_array_equal(a[people % 5 == 4], b[people % 5 == 4])

    def test_no_self_or_other_crop_as_anchor(self):
        # Only frame 1 of the matching condition can anchor frame 0.
        people = np.repeat(np.arange(40), 4)
        frames = np.tile([0, 0, 1, 1], 40)
        kind = np.tile(['full', 'crop', 'crop', 'full'], 40)
        target = (frames == 0) & (kind == 'full')
        result = study.transfer_trials(frames, people, kind, people >= 0, target,
                                       np.tile([90, 80, 70, 15], 40), np.tile([17, 60, 50, 16], 40),
                                       np.full(40, 16))
        self.assertEqual(result['trials'], 40)
        self.assertEqual(result['mean']['offset_mae'], 0.)
        self.assertEqual(result['mean']['anchor_mae'], 1.)

    def test_published_aggregates_and_guards(self):
        report = json.loads(angles.WEIGHTS.with_name('angles_study.json').read_text())
        self.assertEqual(report['portrait_training_views'], 1618)
        lower = report['lower_outline']
        self.assertLess(lower['supported']['paired_change']['lower_mae']['ci95'][1], 0)
        self.assertNotIn('mean', lower['raised_arm'])
        self.assertEqual(lower['supported']['n'], angles.load_lower(angles.WEIGHTS)['validation']['n'])
        self.assertEqual(report['sessions']['crop']['pairs']['n'], 97)
        self.assertIn('paired_change', report['relative_offset']['hidden_portrait'])


if __name__ == '__main__':
    unittest.main()
