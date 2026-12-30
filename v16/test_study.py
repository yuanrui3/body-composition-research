import unittest
import numpy as np
import study16 as study


class Folds(unittest.TestCase):
    def test_no_held_out_label_in_fit(self):
        rng=np.random.default_rng(1602)
        x=rng.normal(size=(15,10))
        target=rng.normal(size=15)
        initial=study.correction(x,target,4)
        target[4]+=5000
        self.assertEqual(initial,study.correction(x,target,4))

    @unittest.skipUnless(study.appearance.SHADOW.exists(), 'Requires private pilot fit')
    def test_true_shape_cannot_be_changed_by_appearance(self):
        w=study.appearance.load_shadow()
        self.assertFalse(w['apply_to_estimate'])
        self.assertFalse(w['field_validated'])
        self.assertIn('012345',w['fits'])

    def test_constant_columns(self):
        self.assertEqual(study.correction(np.ones((10,4)),np.arange(10),3),0.)


if __name__=='__main__':
    unittest.main()
