"""End-to-end manifest tests using generated pixel codes and a stub, never human data."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

if __package__:
    from . import mosaic
else:
    import mosaic


class SiteTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.images = self.root/'photos.csv'
        self.refs = self.root/'references.csv'
        self.rows = []
        with self.refs.open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(mosaic.change.external.REFERENCES.split(','))
            for i in range(43):
                split = 'development' if i == 0 else 'test'
                for visit, day in enumerate(('2025-01-10', '2025-08-08')):
                    key = (f'p{i:03}', f'v{visit}', day)
                    writer.writerow((*key, 'DXA', 'scanner', 20+visit, 'yes', 'yes', 'yes'))
                    for s, (height, pose) in enumerate(mosaic.PANEL):
                        img = f'f{i}_{visit}_{s}.png'
                        if i == 42 and s == 0 and visit:
                            img = '-'
                        else:
                            Image.new('RGB', (4, 4), (i, visit, s)).save(self.root/img)
                        self.rows.append([*key, split, 'unknown', height, pose, img])
        self.write()
        def score(rgb):
            i, v, s = map(int, rgb[0, 0])
            if i == 41 and v and s == 1:
                return None
            return 20+v+(-1 if s < 2 else 1)
        mock = patch.object(mosaic.change, 'frozen_scorer', return_value=score)
        mock.start()
        self.addCleanup(mock.stop)

    def write(self):
        with self.images.open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(mosaic.change.IMAGES.split(','))
            writer.writerows(self.rows)

    def test_panel_and_dxa(self):
        with patch.object(mosaic.change.external, '_references', side_effect=AssertionError):
            r = mosaic.screen(self.images, confirmed=True)
        self.assertFalse(r['dxa_read'])
        self.assertTrue(r['meets_image_counts'])
        c = r['coverage']['test']
        self.assertEqual([c[k] for k in ('offered', 'missing', 'unsupported', 'retained')], [42, 1, 1, 40])
        self.assertEqual(list(c['supported_by_setup'].values()), [41, 41, 42, 42])
        d = mosaic.evaluate(self.images, self.refs, r['selection_sha256'], confirmed=True)
        self.assertEqual((d['matched_trials'], d['unmatched_trials']), (6, 30))
        self.assertEqual(d['test']['decision'], 'drop_multi_photo_claim')
        self.assertAlmostEqual(d['test']['mae']['unmatched'], 2/3)
        self.assertEqual(d['test']['mae']['matched'], 0)
        self.assertEqual(d['test']['mae']['no_change'], 1)
        self.assertEqual(d['test']['mae']['best_single'], 0)

    def test_locked_setup_and_permissions(self):
        with self.assertRaises(mosaic.change.Invalid):
            mosaic.screen(self.images)
        r = mosaic.screen(self.images, confirmed=True)
        for row in self.rows[:8]:
            row[4] = 'female'
        self.write()
        with self.assertRaisesRegex(mosaic.change.Invalid, 'digest'):
            mosaic.evaluate(self.images, self.refs, r['selection_sha256'], confirmed=True)
        self.rows[0][6] = 'wrong_pose'
        self.write()
        with self.assertRaisesRegex(mosaic.change.Invalid, 'four fixed'):
            mosaic.screen(self.images, confirmed=True)


if __name__ == '__main__':
    unittest.main()
