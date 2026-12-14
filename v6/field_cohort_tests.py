"""Synthetic inputs only. No participant list or private pictures required."""
from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import field_cohort as cohort


class FieldCohortTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / 'cohort'
        self.folder.mkdir()
        self.path = self.folder / 'private_manifest.csv'
        self.a = dict(person_id='private_A', image='a.png', age='35', photo_visit='v1',
                      bia_visit='v1', reference_pct='23.7', reference_method='BIA',
                      device='test device', cohort='test cohort')
        self.b = dict(self.a, person_id='private_B', image='b.png', reference_pct='27.8')
        Image.new('RGB', (10, 10), 'red').save(self.folder / 'a.png')
        Image.new('RGB', (10, 10), 'blue').save(self.folder / 'b.png')

    def write(self, *rows):
        with self.path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=cohort.HEADER)
            writer.writeheader()
            writer.writerows(rows)

    def test_eligibility_and_pairing(self):
        for changes in [dict(person_id='PRIVATE_A'), dict(age=17), dict(age='NaN'),
                        dict(reference_pct=0), dict(reference_pct=100), dict(reference_pct='inf'),
                        dict(reference_method='model'), dict(reference_method='DXA'),
                        dict(bia_visit='v2'), dict(device='different'), dict(cohort='different'),
                        dict(photo_visit='', bia_visit=''), dict(person_id=''), dict(image='a.png')]:
            with self.subTest(changes=changes), self.assertRaises(cohort.ManifestError):
                self.write(self.a, dict(self.b, **changes))
                cohort._read(self.path)
        self.write()
        with self.assertRaises(cohort.ManifestError):
            cohort._read(self.path)
        self.path.write_text('person_id,image\n')
        with self.assertRaises(cohort.ManifestError):
            cohort._read(self.path)

    def test_path_escapes(self):
        outside = self.folder.parent / 'outside.png'
        outside.write_bytes((self.folder / 'a.png').read_bytes())
        (self.folder / 'link.png').symlink_to(outside)
        for name in [str(outside), '../outside.png', 'link.png', 'https://example.org/test.png']:
            with self.subTest(name=name), self.assertRaises(cohort.ManifestError):
                self.write(dict(self.a, image=name))
                cohort._read(self.path)

    def test_duplicate_decoded_pixels_fail_even_if_rejected(self):
        self.write(self.a, self.b)
        Image.new('RGB', (10, 10), 'red').save(self.folder / 'b.png', compress_level=0)
        with patch.object(cohort.media, 'make_pose'), \
                patch.object(cohort.field, 'inspect', return_value=({}, dict(accepted=False, reasons=['no_pose']))), \
                self.assertRaisesRegex(cohort.ManifestError, 'pixels'):
            cohort.study(self.path, confirmed=True)

    def test_aggregate_only_with_missing_profile(self):
        self.write(self.a, self.b)
        widths = [.9] * 6
        views = [dict(accepted=True, widths=widths), dict(accepted=False, reasons=['no_pose'])]
        with patch.object(cohort.media, 'make_pose'), \
                patch.object(cohort.field, 'inspect', side_effect=[(v, v) for v in views]):
            report = cohort.study(self.path, confirmed=True)
        for arm in ('field_fivefold', 'frozen_studio_single'):
            self.assertEqual(report[arm]['usable'], 1)
            self.assertEqual(report[arm]['total'], 2)
            self.assertEqual(report[arm]['status'], 'insufficient_coverage')
        self.assertEqual(report['rejection_counts'], {'no_pose': 1})
        for token in ('private', '23.7', '27.8', 'a.png', 'test cohort', 'test device', 'widths'):
            self.assertNotIn(token, json.dumps(report))

    def test_cli_distinguishes_transfer_from_refit(self):
        rows = []
        for i in range(45):
            name = f'still{i}.png'
            Image.new('RGB', (32, 32), (i, 0, 0)).save(self.folder/name)
            rows.append(dict(self.a, person_id=f'synthetic{i}', image=name, reference_pct=15 + i/3))
        self.write(*rows)

        def simulated(rgb, pose):
            v = dict(accepted=True, reasons=[], widths=[.8 + int(rgb[0,0,0])/200]*6)
            return v, v

        out = StringIO()
        with redirect_stdout(out), patch.object(cohort.media, 'make_pose'), \
                patch.object(cohort.field, 'inspect', side_effect=simulated):
            self.assertEqual(cohort.main([str(self.path), '--confirm-paired-bia']), 0)
        self.assertNotIn('synthetic', out.getvalue())
        result = json.loads(out.getvalue())
        self.assertEqual(result['frozen_studio_single']['all_usable']['n'], 45)
        self.assertEqual(result['field_fivefold']['cv']['n'], 45)
        self.assertEqual(result['field_fivefold']['refit_vs_single']['delta_mae']['mean'], 0)

    def test_cli_requires_attestation_and_hides_failed_paths(self):
        for args in ([], ['--confirm-paired-bia']):
            self.write(dict(self.a, image='private_missing.png') if args else self.a)
            out = StringIO()
            with redirect_stdout(out), patch.object(cohort.media, 'make_pose', side_effect=AssertionError):
                self.assertEqual(cohort.main([str(self.path), *args]), 2)
            self.assertEqual(json.loads(out.getvalue())['status'], 'withheld')
            self.assertNotIn('private', out.getvalue())
