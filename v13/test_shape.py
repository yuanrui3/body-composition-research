"""Known-shape and adverse-input checks. No stored participant measurements."""
from collections import Counter
from dataclasses import replace
from unittest import TestCase

import numpy as np

from . import shape as s,study


def example(degrees,diameters,tilt=0,roll=0,scale=1.,mirror=False):
    yaw=np.deg2rad(degrees)
    tilt=np.deg2rad(tilt)
    roll=np.deg2rad(roll)
    r=np.array([[np.cos(roll),-np.sin(roll),0],[np.sin(roll),np.cos(roll),0],[0,0,1]])
    down=np.array([0,np.cos(tilt),np.sin(tilt)])
    across=np.array([np.cos(yaw),-np.sin(yaw)*np.sin(tilt),np.sin(yaw)*np.cos(tilt)])
    xyz=np.stack([.35*across,-.35*across,down+.21*across,down-.21*across])@r.T
    if mirror:
        xyz[:,0]*=-1
    xy=scale*xyz[:,:2]+[31,72]
    f,d=diameters.T
    oblique=np.hypot(f*np.cos(yaw),d*np.sin(yaw))/np.cos(tilt)
    return dict(xy=xy,xyz=xyz*scale+[.1,.2,.3],sections=[[v,v,True] for v in oblique],
                view='front' if degrees==0 else 'side' if abs(degrees)==90 else 'other_view')


class Geometry(TestCase):
    def setUp(self):
        self.d=np.column_stack([[.76,.72,.68,.63,.65,.7,.73,.77,.79],
                                [.54,.51,.49,.45,.47,.49,.50,.54,.55]])
        self.views=[s.view(example(a,self.d,tilt=3*i,roll=-7*i,scale=1+2*i,mirror=i%2))
                    for i,a in enumerate([0,30,-60,90,90])]

    def test_rotations_and_recovery(self):
        for a,v in zip([0,30,-60,90,90],self.views,strict=True):
            np.testing.assert_allclose(v.cosine2,np.cos(np.deg2rad(a))**2,atol=1e-12)
            np.testing.assert_allclose(s.project(self.d,v),v.width,atol=1e-12)
        np.testing.assert_allclose(s.reconstruct(self.views),self.d,atol=1e-12)
        np.testing.assert_allclose(s.reconstruct(self.views[::-1]),self.d,atol=1e-12)

    def test_mesh_is_closed_and_oriented(self):
        vertices,faces=s.mesh(self.d)
        self.assertEqual(vertices.shape,(578,3))
        self.assertEqual(faces.shape,(1152,3))
        counts=Counter((int(a),int(b)) for f in faces for a,b in zip(f,np.roll(f,-1)))
        for (a,b),n in counts.items():
            self.assertEqual(n,1)
            self.assertEqual(counts[b,a],1)
        self.assertAlmostEqual(study.triangles_volume(vertices,faces)/s.volume(self.d),
                               np.sin(np.pi/32)/(np.pi/32),places=10)
        np.testing.assert_allclose(np.ptp(vertices[:-2].reshape(9,64,3),axis=1)[:,[0,2]],self.d)

    def test_known_volume_and_perimeter(self):
        circle=np.full((9,2),.6)
        np.testing.assert_allclose(s.circumference(circle),.6*np.pi)
        self.assertAlmostEqual(s.volume(circle),.8*.09*np.pi)
        conic=np.repeat(np.linspace(.4,.8,9)[:,None],2,axis=1)
        self.assertAlmostEqual(s.volume(conic),np.pi*.8*(.2**2+.2*.4+.4**2)/3)
        self.assertAlmostEqual(s.features(circle)[2],1.)
        with self.assertRaises(ValueError):
            s.mesh(self.d[:8])

    def test_no_angular_information(self):
        self.assertIsNone(s.reconstruct(self.views[:2]))
        side=s.view(example(-90,self.d))
        self.assertIsNone(s.reconstruct([side,self.views[-1],replace(side,bin='front')]))
        self.assertIsNone(s.reconstruct([self.views[0]]*9))
        self.assertIsNone(s.view(example(0,self.d,tilt=60)))
        bad=example(45,self.d)
        bad['xyz'][1,0]=np.nan
        self.assertIsNone(s.view(bad))
        bad=example(0,self.d)
        bad['xyz'][2:]=bad['xyz'][2:][::-1]
        self.assertIsNone(s.view(bad))

    def test_outlier_and_occlusion(self):
        base=self.views[0]
        bad=replace(base,width=base.width+.25,raw=base.raw+.25,resolved=np.zeros(9,bool))
        group=self.views*2+[bad]
        corrected=s.reconstruct(group)
        raw=s.reconstruct(group,'raw')
        self.assertLess(np.abs(corrected-self.d).max(),.008)
        self.assertLess(np.abs(corrected-self.d).mean(),np.abs(raw-self.d).mean())
        missing=np.ones(9)
        missing[4]=np.nan
        self.assertIsNone(s.reconstruct([replace(v,width=v.width*missing) for v in self.views]))

    def test_held_frame_is_excluded(self):
        # Changing the reserved widths moves their error by the injected amount.
        self.assertIsNone(study.holdout(self.views))  # Only two binned donors remain.
        series=[s.view(example(0,self.d,tilt=9))]+self.views
        first=study.holdout(series)[0]
        np.testing.assert_allclose(first['canonical'],0,atol=1e-10)
        last=self.views[-1]
        changed=study.holdout(series[:-1]+[replace(last,width=last.width+.09)])[0]
        np.testing.assert_allclose(changed['canonical'],9,atol=1e-10)
        self.assertIsNone(study.holdout(self.views[:-1]))

    def test_aggregate_geometry(self):
        frames=[example(a,self.d,tilt=10) for a in (0,0,45,70,90,90)]
        for f in frames:
            f['profile']=np.full(6,.15)
        x,shapes,report=study.geometry([dict(frames=frames)],np.array([1]))
        np.testing.assert_allclose(x['canonical'][0],s.features(self.d))
        self.assertEqual(report['mesh_count'],1)
        self.assertNotIn('median_diameters',report)
        self.assertEqual(shapes['front'].shape,(1,9))
