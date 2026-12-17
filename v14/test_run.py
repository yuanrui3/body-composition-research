"""Local CLI checks with fictional records and synthetic views."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from . import models, run
from v13.test_shape import example


class ResearchCLI(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.record = self.root/'input.json'
        self.content = dict(age=35, female=1, height_cm=167, weight_kg=65)
        self.record.write_text(json.dumps(self.content))
        self.raw = run.read_record(self.record)
        self.images = [np.full((540, 960, 3), i, np.uint8) for i in range(3)]
        self.d = np.tile([.64, .48], (9, 1))

    def check(self, research=True, angles=(0, 35, 90), images=None):
        result = [(example(a, self.d), {}) for a in angles]
        with (patch.object(run.media13, 'inputs', return_value=self.images if images is None else images),
              patch.object(run.media13, 'inspect', side_effect=result)):
            return run.analyze(['a', 'b', 'c'], same_session=True, studio=research, research=research,
                               record=self.record if research else None, detector=object())

    def test_strict_record(self):
        self.assertEqual(self.raw.shape, (1, 11))
        for update in [dict(age=True), dict(height_cm=0), dict(female='1'), dict(age=16),
                       dict(female=2), dict(weight_kg=None), dict(fat=12), dict(weight_kg=np.nan)]:
            self.record.write_text(json.dumps({**self.content, **update}))
            with self.assertRaises(ValueError):
                run.read_record(self.record)
        for s in ('{}', '[]', '{"age":30,'+json.dumps(self.content)[1:]):
            self.record.write_text(s)
            with self.assertRaises(ValueError):
                run.read_record(self.record)

    def test_session_flags(self):
        for args in [dict(same_session=False), dict(same_session=True, record=self.record),
                     dict(same_session=True, research=True, record=self.record),
                     dict(same_session=True, studio=True, research=True)]:
            with self.assertRaises(ValueError):
                run.analyze([], **args)
        with self.assertRaises(ValueError):
            list(run.media13.inputs([self.record, self.record]))

    def test_withhold(self):
        with patch.object(run, 'load', side_effect=AssertionError('fit unexpectedly loaded')):
            field = self.check(research=False)
            self.assertTrue(field['reconstructed'])
            self.assertEqual(field['status'], 'geometry_only')
            self.assertNotIn('records_pct', field)
            self.assertEqual(self.check(angles=(0, 0, 0))['reason'], 'insufficient_geometry')
            self.assertEqual(self.check(images=[self.images[0]]*3)['reason'], 'duplicate_or_reflection')
            self.assertEqual(self.check(images=[self.images[0][:200]])['reason'], 'different_studio_framing')

    def test_independent_scores_and_range_checks(self):
        x = np.c_[self.raw, run.shape.features(self.d)[None, :]]
        records = models.fit(np.vstack([self.raw-1, self.raw+1]), np.array([25., 35.]))
        joint = models.fit(np.vstack([x-.1, x+.1]), np.array([23., 33.]))
        with patch.object(run, 'load', return_value=dict(records=records, v14=joint)):
            out = self.check()
            self.assertEqual((out['v14_pct'], out['records_pct']), (28., 30.))
            self.assertFalse(set(self.content) & set(out))
            joint['high'][-1] = 0
            out = self.check()
            self.assertIn('v14_withheld', out)
            self.assertNotIn('v14_pct', out)
            self.assertEqual(out['records_pct'], 30.)
            records['reference_range'] = [31, 40]
            self.assertEqual(self.check()['status'], 'withheld')

    def test_serialized_model(self):
        m = run.load()
        self.assertEqual(set(m), {'records', 'v14'})
        for k, w in m.items():
            self.assertEqual(len(w['coef']), len(models.COLUMNS[k]))
            bad = dict(w, scale=[0.]*len(w['coef']))
            with self.assertRaises(ValueError):
                models.validate(bad, k)
        (self.root/'weights.json').write_text('{}')
        (self.root/'study.json').write_text('{"weights_sha256": "invalid"}')
        with self.assertRaises(ValueError):
            run.load(self.root)
