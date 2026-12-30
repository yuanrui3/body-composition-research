"""Check the rounded aggregate reports against their series and comparator results."""
import json
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]

def read(version,name='results'):
    return json.loads((ROOT/f'v{version}'/(name+'.json')).read_text())


class Published(unittest.TestCase):
    def test_matches(self):
        base=read(25)
        self.assertEqual((base['fixed'],base['four']),(96,86))
        for name in ('results','outline_results'):
            r=read(26,name)
            self.assertEqual((r['offered'],r['fixed'],r['common'],r['four']),(106,96,96,86))
            for model in ('v24','v25'):
                for k in ('gap','within','between','all','lean','other'):
                    self.assertEqual(base['models'][model][k],r['models'][model][k])
            self.assertEqual(r['models']['v26']['lean']['n'],9)
            self.assertEqual(r['repeats']['count'],10)
            self.assertTrue(r['checks']['gap'])
            for k in ('lean','overall','other'):
                self.assertFalse(r['checks'][k])

    def test_diagnostic(self):
        r=read(26,'outline_results')
        shared=read(26,'shared_results')['outline']
        self.assertEqual(r['models']['v26']['gap'],shared['gap']['dynamic'])
        self.assertLess(shared['gap']['shared'],shared['gap']['dynamic'])
        self.assertGreater(shared['lean']['shared'],shared['lean']['dynamic'])
        self.assertEqual(r['visibility']['retained']['abdomen'],385)
        self.assertEqual(read(26)['visibility']['retained']['abdomen'],28)


if __name__=='__main__':unittest.main()
