"""Interface, aggregation and numerical checks. No dataset or fitted model required."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
import fusion as f


class FusionTests(unittest.TestCase):
    def read(self, changes, **kw):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'schema.csv'
            with path.open('w', newline='') as out:
                w = csv.DictWriter(out, fieldnames=f.BASE + f.SHAPE + f.META + f.CUES + ('cohort', 'group'))
                w.writeheader()
                for row in changes:
                    record = dict.fromkeys(f.SHAPE, .6)
                    record.update(person_id='a', reference_method='A', cohort='one')
                    w.writerow({**record, **row})
            return f.read_csv(path, **kw)

    def test_median_and_missing(self):
        data, src = self.read([dict(vein_score=0), dict(vein_score=2), dict(shape1='', shape2=9)])
        self.assertEqual(src['rows'], 3)
        self.assertEqual(len(data), 1)
        self.assertEqual(data['a']['vein_score'], 1.)
        self.assertEqual(data['a']['shape2'], .6)
        self.assertNotIn('muscle_score', data['a'])
        report, weights = f.study(data, src)
        self.assertEqual(report['eligible']['n'], 0)
        self.assertEqual(weights['models'], {})

    def test_separation(self):
        for change in (dict(cohort='two'), dict(reference_method='B')):
            with self.assertRaises(ValueError):
                self.read([{}, change])
            _, src = self.read([{}, change], method='A', cohort='one')
            self.assertEqual(src['rows'], 1)

    def test_fail_closed(self):
        for rows in ([dict(female=0), dict(female=1)], [dict(shape3='NaN')],
                     [dict(group='x'), dict(group='y')], [dict(age=14)],
                     [dict(reference_pct=101)], [dict(person_id='')]):
            with self.assertRaises(ValueError):
                self.read(rows)

    def test_inference_contract(self):
        d = dict.fromkeys(f.SHAPE, .6)
        m = dict(fields=list(f.SHAPE), center=[.5]*6, scale=[.1]*6,
                 coef=[1]*6, intercept=20, low=[.4]*6, high=[.8]*6)
        w = dict(schema=f.SCHEMA, models={'shape': m}, cohort='a', reference_method='BIA')
        self.assertAlmostEqual(f.predict(w, d), 26)
        self.assertAlmostEqual(f.predict(w, dict(d, group='omitted', face_ratio=1)), 26)
        for extra in [dict(shape1=''), dict(shape1=4), dict(reference_method='DXA')]:
            with self.assertRaises(ValueError):
                f.predict(w, dict(d, **extra))

    def test_derived_terms_and_paired_intervals(self):
        row = dict(zip(f.META, [22, 1, 200, 80]))
        self.assertEqual(f.design(row, list(f.META)), [1] + [22, 200, 80, 20, 400]*2)
        a = np.array([-2., 1., 0., -1.])
        self.assertEqual(f.compare(a, a)['ci95'], [0., 0.])


if __name__ == '__main__':
    unittest.main()
