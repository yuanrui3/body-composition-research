"""Unit tests use artificial arrays and fictitious study rows only."""
import csv, json, tempfile, unittest, os
from pathlib import Path
import numpy as np
from unittest.mock import patch
from face import features, _group, _radii, model_path
from face_audit import audit

class FaceTests(unittest.TestCase):
    def test_format(self):
        with self.assertRaises(ValueError):features(np.ones((50,50,3),float))
        with patch.dict(os.environ,{'FACE_LBP_XML':'does_not_exist.xml'}):
            self.assertEqual(features(np.zeros((90,90,3),np.uint8))['status'],'detector_unavailable')
    def test_blank(self):
        if model_path() is None:self.skipTest('optional XML absent')
        r=features(np.zeros((256,256,3),np.uint8))
        self.assertEqual(r['status'],'no_face')
        self.assertIsNone(r['face_ratio'])
    def test_multiple(self):
        boxes=np.array([[0,0,60],[1,2,60],[2,0,61],[101,101,60],[100,100,60],[100,102,60],[500,500,60]])
        self.assertEqual(len(_group(boxes)),2)
    def test_edges(self):
        a=np.zeros((240,240,3),np.uint8)
        a[:170,40:200]=175
        a[170:,60:180]=175
        m,l=_radii(a)
        self.assertAlmostEqual(l['width']/m['width'],.75,delta=.03)
        with patch('face.model_path',return_value=Path(__file__)),patch('face._detect',return_value=[(np.array([40,40,160]),5)]):
            result=features(a)
            self.assertAlmostEqual(result['face_ratio'],.75,delta=.03)
            json.dumps(result,allow_nan=False)
            self.assertIsNone(features(np.zeros_like(a))['face_ratio'])
    def test_groups_and_missing(self):
        rows=[[i,18+i%8,'same_device',.8+i%8/100 if i%7 else '',('A' if i<30 else 'B'),
               22+i%12,i%2,165+i%17,56+i%25] for i in range(60)]
        def run(records):
            with tempfile.TemporaryDirectory() as t:
                f=Path(t)/'test.csv'
                with f.open('w',newline='') as h:
                    w=csv.writer(h)
                    w.writerow('person_id reference_pct reference_method face_ratio group age female height_cm weight_kg'.split())
                    w.writerows(records)
                return audit(f)['face_plus_metadata_vs_metadata']
        a=run(rows)
        self.assertEqual((a['usable'],a['eligible']),(51,60))
        self.assertEqual(len(a['groups']),2)
        self.assertLess(a['delta_mae']['mean'],0)
        self.assertEqual(run([r[:4]+['']+r[5:] for r in rows])['candidate_error'],a['candidate_error'])
        with self.assertRaises(ValueError):run(rows+[rows[0]])

if __name__=='__main__':unittest.main()
