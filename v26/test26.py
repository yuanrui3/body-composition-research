"""Synthetic tests without reading samples or model weights."""
import unittest
import numpy as np
import model26 as m
import study26 as study
from visibility import assess,parts


def scene():
    k=np.zeros((22,4))
    k[:6,:2]=[[83,96],[173,96],[74,150],[182,150],[104,173],[152,173]]
    k[:6,2]=1
    k[12:16,:2]=[[101,224],[155,224],[104,335],[152,335]]
    k[12:16,2]=1
    lab=np.zeros((384,256),np.uint8)
    lab[90:220,85:172]=4
    lab[220:350,85:172]=6
    lab[96:160,65:85]=14
    lab[96:160,172:190]=15
    return dict(k=k,lab=lab,confidence=np.full_like(lab,250),
                fg=np.where(lab,2,1),lines=np.array([[80,173,176,173]]))


class Regions(unittest.TestCase):
    def test_parts_and_tool(self):
        frame=scene()
        seg,_,_,tool=parts(frame)
        self.assertEqual([seg[125,128],seg[140,75],seg[182,104],seg[286,130],seg[173,128]],[1,2,3,4,5])
        keep,why,_=assess(frame,True)
        self.assertFalse(keep[3] or keep[5])
        self.assertIn('equipment',why[3])
        self.assertIn('covered_legs',why[5])
        frame['lines']=np.array([[104,100,104,240]])
        self.assertFalse(parts(frame)[3].any())

    def test_outline_and_draping(self):
        frame=scene()
        frame['k'][4:6,2]=0
        self.assertFalse(assess(frame)[0][3])
        self.assertTrue(assess(frame,True)[0][3])
        frame['lab'][90:230,85:172]=7
        self.assertFalse(assess(frame,True)[0][3])
        self.assertIn('draped_clothing',assess(frame,True)[1][1])

    def test_mask_invariance(self):
        b=np.arange(36,dtype=float).reshape(2,6,3)
        mask=np.ones((2,6),bool)
        mask[:,1]=mask[0,3]=False
        def features():return m.encode(np.zeros((6,3)),np.ones(6),b,mask).reshape(6,3)
        first=features()
        b[~mask]=np.nan
        np.testing.assert_array_equal(first,features())
        np.testing.assert_array_equal(first[1],0)
        np.testing.assert_allclose(first[3],b[1,3]*np.sqrt(6/5))
        mask[:]=True
        with self.assertRaises(ValueError):features()

    def test_gates(self):
        x=np.random.default_rng(26).normal(size=(2,6,32))
        keep=np.ones(x.shape[:2],bool)
        w=dict(bases=np.zeros((6,24,32)),direction=np.zeros(32),min_sim=-1.,bounds=[10,30])
        h=dict(center=np.zeros((6,32)),scale=np.ones(6),
               head=dict(beta=np.zeros((1,192)),bias=20.),
               cor=dict(center=np.zeros((1,192)),scale=np.ones(1),coef=np.zeros(194),location=20.,spread=1.))
        def status(ids):return m.decision((w,),h,x[ids],keep[ids])['status']
        self.assertEqual(status([0]),'need_views')
        self.assertEqual(status([1,1]),'duplicate')
        keep[:,2:]=False
        x[:,2:]=np.nan
        self.assertEqual(status([0,1]),'supported')
        keep[0,1]=False
        self.assertEqual(status([0,1]),'occlusion')
        keep[0,1]=True
        w['min_sim']=.99
        self.assertEqual(status([0,1]),'appearance')
        x[0,0]=np.nan
        self.assertEqual(status([0,1]),'regions')

    def test_holdout(self):
        rng=np.random.default_rng(26)
        n=25
        folds=np.arange(n)%5
        rows=rng.normal(size=(n,4,6,32))
        masks=rng.random(rows.shape[:3])>.4
        masks[:,:,:2]=True
        styles=rng.normal(size=(n,6,6,32))
        y=rng.normal(22,4,n)
        f=np.arange(n)%2==1
        data=(np.zeros((n,1,2,1,1)),rows,y,f,None,rows[:,0],styles)
        d=study.old.differences(rows[:,0],styles)
        first=study.evaluate(data,masks,d,folds)
        self.assertFalse(np.allclose(first[0][:,0],first[0][:,1]))
        held=folds==2
        y[held]+=12
        f[held]=~f[held]
        d[held]*=2
        for a,b in zip(first,study.evaluate(data,masks,d,folds)):
            np.testing.assert_allclose(a[held],b[held],atol=1e-8)


if __name__=='__main__':unittest.main()
