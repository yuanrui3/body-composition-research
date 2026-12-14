"""Test calibration with synthetic visits. No real dates, people or photo files."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import calibration as cal
import calibration_study as study
import portrait
import predict


class VisitTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/'local'
        self.root.mkdir()
        self.manifest = self.root/'secret.json'
        self.data = dict(one_adult=True, visits=[])
        for j in range(3):
            date = f'2024-0{j+1}-11'
            photos = [f'private-{j}-{i}.png' for i in (1, 2)]
            for i, name in enumerate(photos):
                Image.new('RGB', (40, 60), (2*j+i, 0, 0)).save(self.root/name)
            self.data['visits'].append(dict(date=date, photos=photos))
        self.visits = self.data['visits']
        for i, pct in enumerate([21.7, 22.4]):
            self.visits[i]['measurement'] = dict(date=self.visits[i]['date'], method='BIA',
                                                  device='private-device', measured_pct=pct)
        self.model = portrait.load(portrait.WEIGHTS)
        self.fake = patch.object(portrait, 'measure', side_effect=lambda image, pose:
                                 dict(accepted=True, passed=5, reasons=[], index=int(image[0, 0, 0])))
        self.fake.start()
        self.addCleanup(self.fake.stop)
        design = patch.object(portrait, 'design', side_effect=lambda row:
                              self.model['center']*(1+.004*row['index']) if row['accepted'] else None)
        design.start()
        self.addCleanup(design.stop)

    def write(self):
        self.manifest.write_text(json.dumps(self.data))

    def evaluate(self, research=True):
        self.write()
        return cal.analyze(self.manifest, research=research, pose=object(), details=True)

    def test_no_measurements_in_quality_mode(self):
        out = self.evaluate(False)
        self.assertEqual(out['status'], 'quality_check_only')
        self.assertNotIn('pct', json.dumps(out))
        self.assertEqual([r['eligible'] for r in out['visits']], [2, 2, 2])

    def test_later_reference_never_changes_estimate(self):
        result = self.evaluate()
        self.assertEqual(result['adjusted_followups'], 2)
        self.assertEqual(result['measured_checks'], 1)
        self.assertEqual(result['held_out_mae_pp']['unchanged'], .7)
        self.assertFalse(result['longitudinally_validated'])
        self.assertFalse(result['field_validated'])
        self.assertNotIn('private', json.dumps(result))
        self.assertNotIn('2024-', json.dumps(result))
        baseline, followup, third = result['visits']
        self.assertNotIn('experimental_adjusted_bia_pct', baseline)
        self.assertNotIn('held_out_check', third)
        self.assertAlmostEqual(followup['experimental_adjusted_bia_pct'],
                               21.7+followup['photo_change_pp'], delta=.006)
        self.visits[1]['measurement']['measured_pct'] = 29.4
        changed = self.evaluate()
        self.assertEqual(changed['visits'][2], third)
        first_check = followup.pop('held_out_check')
        changed_check = changed['visits'][1].pop('held_out_check')
        self.assertEqual(followup, changed['visits'][1])
        self.assertAlmostEqual(changed_check['adjusted_error_pp']-first_check['adjusted_error_pp'], -7.)
        self.assertEqual(first_check['unchanged_error_pp'], -.7)
        self.assertEqual(first_check['measured_change_pp'], .7)

    def test_ineligible_baseline_or_followup(self):
        self.visits[-1]['photos'].pop()
        r = self.evaluate()
        self.assertEqual(r['adjusted_followups'], 1)
        self.assertNotIn('experimental_adjusted_bia_pct', r['visits'][-1])
        self.visits[0]['photos'].pop()
        self.assertEqual(self.evaluate()['reasons'], ['insufficient_baseline_portraits'])
        del self.visits[0]['measurement']
        self.assertEqual(self.evaluate()['reasons'], ['missing_measured_baseline'])

    def test_device_and_date_mismatch_and_invalid_numbers(self):
        m = self.visits[1]['measurement']
        for update in [dict(method='DXA'), dict(date=self.visits[0]['date']), dict(method='model'),
                       dict(device='other'), dict(measured_pct=True), dict(measured_pct='22'),
                       dict(measured_pct=np.nan), dict(measured_pct=0), dict(measured_pct=101)]:
            self.visits[1]['measurement'] = dict(m, **update)
            with self.assertRaises(cal.InvalidVisit):
                self.evaluate()
        self.visits[1]['measurement'] = m
        self.visits.reverse()
        with self.assertRaisesRegex(cal.InvalidVisit, 'use_distinct_dates_in_order'):
            self.evaluate()

    def test_path_escape_and_duplicate_pixels_across_dates(self):
        original = self.visits[-1]['photos'][-1]
        f = self.root / original
        outside = self.root.parent/'outside.png'
        outside.write_bytes(f.read_bytes())
        (self.root/'link.png').symlink_to(outside)
        for name in ['../outside.png', str(outside), 'link.png', 'https://example.org/file.jpg']:
            self.visits[-1]['photos'][-1] = name
            with self.assertRaises(cal.InvalidVisit):
                self.evaluate()
        self.visits[-1]['photos'][-1] = original
        Image.new('RGB', (40, 60), (0, 0, 0)).save(f, compress_level=0)
        with self.assertRaisesRegex(cal.InvalidVisit, 'duplicate_input'):
            self.evaluate()

    def test_multiple_people_and_invalid_baseline_bounds(self):
        self.visits[0]['measurement']['measured_pct'] = 90
        self.assertEqual(self.evaluate()['reasons'], ['baseline_outside_reference_range'])
        with patch.object(portrait, 'measure', return_value=dict(reasons=['multiple_people'])):
            with self.assertRaisesRegex(cal.InvalidVisit, 'multiple_people'):
                self.evaluate()

    def test_bad_weights_and_single_baseline(self):
        self.visits[1:] = []
        baseline = self.evaluate()
        self.assertEqual(baseline['status'], 'baseline_only')
        self.assertEqual(baseline['measured_checks'], 0)
        with patch.object(portrait, 'load', side_effect=KeyError('secret')):
            with self.assertRaisesRegex(cal.InvalidVisit, 'incompatible_weights'):
                self.evaluate()
            self.assertEqual(self.evaluate(False)['status'], 'quality_check_only')

    def test_cli_with_manifest_and_sanitized_errors(self):
        self.write()
        arguments = ['--calibrate', '--research', str(self.manifest)]
        out = StringIO()
        with patch.object(cal.media, 'make_pose', return_value=object()), redirect_stdout(out):
            self.assertEqual(predict.main(arguments), 0)
        self.assertEqual(json.loads(out.getvalue())['status'], 'research_only')
        self.data['one_adult'] = False
        self.write()
        out = StringIO()
        with redirect_stdout(out):
            self.assertEqual(predict.main(arguments), 2)
        self.assertNotIn('secret', out.getvalue())
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            predict.main(arguments+['--same-session'])


class ControlTests(unittest.TestCase):
    def test_exact_offset_and_no_clipping(self):
        self.assertEqual(cal.correction(19., 21., 25., [6, 36]), (27., None))
        self.assertEqual(cal.correction(19., 21., 35., [6, 36]),
                         (None, 'adjusted_outside_reference_range'))

    def test_splits_are_chronological_across_framings(self):
        first = [(0, 7.), (4, 9.)]
        self.assertIsNone(study.select(first, [(4, 9.), (6, 13.)], 2))
        self.assertIsNone(study.select(first, [(2, 8.), (6, 13.)], 2))
        self.assertEqual(study.select(first, [(5, 11.), (6, 13.)], 2), (8., 12.))

    def test_reading_changes_range_but_not_shift(self):
        options = [dict(crop=[(i, float(i+18)) for i in range(4)])]
        args = ([0], [dict(reference_range=[5, 40])], 'crop', 'crop', 2)
        a, b = [study.control(options, [y], *args)[0] for y in (11., 39.)]
        self.assertEqual(a[1], b[1])
        self.assertTrue(a[2])
        self.assertFalse(b[2])
        self.assertNotEqual(a[0], b[0])

    def test_same_frame_pool_controls(self):
        # The two sets differ by one point for every subject. Changing framing adds three.
        crop = [(i, 15.+(i >= 4)) for i in range(8)]
        full = [(i, p+3) for i, p in crop]
        trial = [dict(crop=crop, full=full)]*40
        effect = study.count_effect(trial, 'crop')['per_set']
        self.assertEqual([v['combinations_per_person'] for v in effect.values()], [16, 36, 16, 1])
        self.assertTrue(all(row['mean_absolute_shift'] == 1. for row in effect.values()))
        paired = study.framing_effect(trial, 'crop', 'full')
        self.assertEqual(paired['first_minus_second']['mean'], 3.)

    def test_saved_study_coverage(self):
        report = json.loads((Path(__file__).parent/'results'/'calibration.json').read_text())
        self.assertEqual(report['participants'], 106)
        self.assertFalse(report['longitudinally_validated'])
        self.assertEqual(report['reference_visits_per_person'], 1)
        self.assertEqual(report['unchanged_baseline_mae_by_construction'], 0)
        self.assertEqual(len(report['conditions']), 4)
        for row in report['conditions'].values():
            self.assertLessEqual(row['supported'], row['n'])
            self.assertEqual(sum(row['folds']), row['n'])
