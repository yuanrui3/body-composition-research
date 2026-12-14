"""Synthetic and aggregate checks. The private workbooks and CSV are never needed."""
import io
import json
from pathlib import Path
import unittest

import numpy as np

import records_transfer as transfer


class RecordsTransferTests(unittest.TestCase):
    def test_health_coding_and_missing_data(self):
        header = 'ID,Age,Sex,Height,Weight,WaistC,Percentage_fat_mass\n'
        row = 'PA001,25,0,160,"62,5",80,25\n'
        other = 'PA002,45,1,180,70,84,16\n'
        missing = 'PA003,38,1,180,70,84,\n'
        n, rows = transfer._health_rows(io.StringIO(header + row + other + missing))
        self.assertEqual(n, 3)
        self.assertEqual(rows, [(25, 1, 160, 62.5, 80, 25), (45, 0, 180, 70, 84, 16)])
        with self.assertRaisesRegex(ValueError, 'one Health&Gait row'):
            transfer._health_rows(io.StringIO(header + row + row))

    def test_source_ranges_and_no_double_counting(self):
        x = np.array([[0., 0.], [0., 1.], [1., 0.]])
        y = np.array([10., 20., 20.])
        test = np.array([[0., 0.], [1., 1.], [2., 2.]])
        pred, keep, rejected = transfer._transfer(x, y, test)
        self.assertGreater(pred[1], y.max())
        self.assertEqual(keep.tolist(), [True, False, False])
        self.assertEqual(rejected, dict(input_range=1, output_range=1))

    def test_target_labels_cannot_adjust_the_fit_or_select_the_subset(self):
        rows = [(22 + i % 8, i % 2, 160 + i % 20, 58 + i % 10, 76 + i % 15,
                 20 + i % 11) for i in range(60)]
        changed = [(*r[:-1], r[-1] + 15) for r in rows]
        a, b = transfer.direction(rows, rows), transfer.direction(rows, changed)
        self.assertEqual(a['rejections'], b['rejections'])
        for subset in ('all_target', 'both_in_range'):
            for name in ('records', 'records_plus_waist'):
                self.assertAlmostEqual(a[subset][name]['bias']['mean'] - 15,
                                       b[subset][name]['bias']['mean'])

    def test_published_v4_errors_and_new_coverage(self):
        report = json.loads((Path(__file__).parent / 'results' / 'records_transfer.json').read_text())
        for direction, n, supported, base, tape in (
                ('czech_to_health', 396, 133, 4.170746, 4.520814),
                ('health_to_czech', 106, 100, 3.117963, 3.300408)):
            result = report[direction]
            self.assertEqual(result['target_n'], n)
            for name, mae in [('records', base), ('records_plus_waist', tape)]:
                self.assertAlmostEqual(result['all_target'][name]['mae'], mae, places=5)
                self.assertEqual(result['both_in_range'][name]['n'], supported)
                self.assertEqual(result['in_range'][name]['n'] +
                                 sum(result['rejections'][name].values()), n)
            paired = result['both_in_range']
            self.assertAlmostEqual(paired['delta_mae']['mean'],
                                   paired['records_plus_waist']['mae'] - paired['records']['mae'])


if __name__ == '__main__':
    unittest.main()
