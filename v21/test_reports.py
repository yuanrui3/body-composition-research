"""Sanity checks for the published paired counts and principal comparisons."""
from pathlib import Path
import json
import unittest

ROOT = Path(__file__).resolve().parents[1]

def report(version, file='results'):
    return json.loads((ROOT/f'v{version}'/(file+'.json')).read_text())

class ReportTests(unittest.TestCase):
    def test_earlier_studies(self):
        self.assertEqual(report(15,'validation')['complete']['adults'],97)
        self.assertEqual(report(16)['all_six']['both']['n'],15)
        self.assertEqual(report(17)['full']['common'],97)
        self.assertEqual(report(18)['same_frames']['adults'],94)
        r=report(19)['all']
        self.assertEqual(r['original_mae']['n'],98)
        self.assertLess(r['three_framing_range']['v19_minus_v18']['ci95'][1],0)

    def test_same_people(self):
        score=report(20)['paired']['all']
        self.assertEqual(score['common'],98)
        self.assertAlmostEqual(score['scores']['v19']['mae'],report(19)['all']['original_mae']['v19'])
        r=report(21)['full']
        self.assertEqual(r['coverage'],[98,96])
        for model in ('full','upper'):
            study=report(21)[model]
            for row in study['paired'].values():
                self.assertEqual(row['n'],row['v20']['n'])
                self.assertEqual(row['n'],row['v21']['n'])
                diff=row['v21']['mae']-row['v20']['mae']
                self.assertAlmostEqual(diff,row['difference']['delta'],delta=.0002)
        lo,hi=r['paired']['all']['difference']['ci95']
        self.assertLess(lo,0)
        self.assertGreater(hi,0)

    def test_transfer(self):
        result=report(21)
        field=result['field']
        self.assertEqual(field['n'],299)
        self.assertEqual(field['geometry'],report(20,'coverage')['field']['ara']['repeated'])
        for model in ('v20','v21','v21_expanded'):
            self.assertEqual(field[model]['repeated'],0)
        self.assertLess(result['full']['stress']['all']['delta']['ci95'][1],0)
        self.assertGreater(result['upper']['stress']['all']['delta']['ci95'][0],0)

if __name__=='__main__':
    unittest.main()
