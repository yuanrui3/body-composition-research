"""Aggregate-only regression tests for the sampling study."""
from pathlib import Path
import json,unittest,math
ROOT=Path(__file__).resolve().parents[1]
v28,v29=[json.loads((ROOT/k/'results.json').read_text()) for k in ('v28','v29')]

class Reports(unittest.TestCase):
    def test_numeric_groups(self):
        def check(x):
            if isinstance(x,dict):
                if 'n' in x:self.assertGreaterEqual(x['n'],10)
                for v in x.values():check(v)
            else:
                self.assertIn(type(x),(int,float))
                self.assertTrue(math.isfinite(x))
        check(v28)
        check(v29)

    def test_eligibility(self):
        for version,x in v28['eligibility'].items():
            self.assertEqual(x['native'],x['combined']+x['upper'])
            self.assertLessEqual(x['both'],min(x['small'],x['native']))
            self.assertLessEqual(x['combined_both'],x['both'])
            self.assertLessEqual(x['changed'],299)
        self.assertEqual(v28['eligibility']['v28']['native'],111)

    def test_playback(self):
        for mode,data in v29.items():
            groups=data['groups']
            full=groups['all']['v28_full']
            self.assertEqual((full['n'],full['checked']),(106,952))
            self.assertLessEqual(data['earlier'],data['stable']+data['idle'])
            for key,row in groups['all'].items():
                self.assertEqual(row['n'],106)
                self.assertEqual(row['lost'],0)
                self.assertLessEqual(row['used'],row['checked'])
                self.assertLessEqual(row['checked'],full['checked'])
                self.assertEqual(row['n'],groups['women'][key]['n']+groups['men'][key]['n'])
                delta=row['paired']
                self.assertLessEqual(delta['low'],delta['change'])
                self.assertLessEqual(delta['change'],delta['high'])
                self.assertAlmostEqual(delta['change'],row['mae']-full['mae'],delta=.002)
        self.assertEqual(v29['playback']['groups']['all']['v29']['checked'],926)

    def test_original_subsets(self):
        x=v28['subsets']
        self.assertEqual(x['complete'],93)
        self.assertAlmostEqual(x['mae']['4']-x['mae']['1'],x['four_minus_one']['change'],delta=.002)
        self.assertEqual(v28['scaling']['playback']['4_to_8']['both'],68)

if __name__=='__main__':unittest.main()
