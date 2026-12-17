"""Upright 3D trunk from elliptical sections under a weak-perspective camera."""
from dataclasses import dataclass

import numpy as np
from scipy.special import ellipe
from .observations import LEVELS

FEATURES = ('waist_per_torso','hip_per_torso','waist_over_hip','waist_depth_over_width',
            'hip_depth_over_width','volume_per_torso_cubed')
WAIST, HIP = slice(2,5), slice(7,9)


@dataclass(frozen=True,repr=False)
class View:
    # Squared projection of the local anatomical left-right axis in the image.
    cosine2: np.ndarray
    foreshortening: float
    width: np.ndarray
    raw: np.ndarray
    resolved: np.ndarray
    bin: str


def unit(v):
    length = np.linalg.norm(v)
    if length < 1e-6 or not np.isfinite(length):
        raise ValueError('Degenerate axis')
    return v/length


def orientation(xy,xyz):
    """Both outputs are expressed in the same rotated detector crop."""
    if xy.shape!=(4,2) or xyz.shape!=(4,3) or not np.isfinite(xy).all() or not np.isfinite(xyz).all():
        raise ValueError('Expected both shoulders and hips')
    vertical = unit(xy[2:].mean(0)-xy[:2].mean(0))
    spine = unit(xyz[2:].mean(0)-xyz[:2].mean(0))
    foreshortening = float(np.linalg.norm(spine[:2]))
    if foreshortening < .84 or unit(spine[:2])@vertical < .96:
        raise ValueError('Out-of-plane tilt or inconsistent axes')
    # Use the image spine for roll and the 3D model for foreshortening.
    h = np.array([vertical[1], -vertical[0], 0.])
    spine = np.r_[vertical*foreshortening,spine[2]]
    def lateral(v):
        return unit(v-spine*(spine@v))
    a,b = lateral(xyz[0]-xyz[1]),lateral(xyz[2]-xyz[3])
    if a@b < .70:
        raise ValueError('Excessive twist')
    alpha = np.clip(LEVELS,0.,1.)[:,None]
    u = (1-alpha)*a+alpha*b
    u /= np.linalg.norm(u,axis=1)[:,None]
    return np.clip((u@h)**2,0,1),foreshortening


def view(frame):
    if 'sections' not in frame:
        return None
    try:
        c,t = orientation(np.asarray(frame['xy'],float),np.asarray(frame['xyz'],float))
    except ValueError:
        return None
    if len(frame['sections'])!=len(LEVELS):
        raise ValueError('Unexpected number of sections')
    data=np.asarray([s if s is not None else [np.nan,np.nan,False] for s in frame['sections']],float)
    if data.shape!=(len(LEVELS),3) or not np.isin(data[:,2],[0.,1.]).all():
        raise ValueError('Unexpected section format')
    data[:,:2] = np.where((data[:,:2]>.16)&(data[:,:2]<1.24), data[:,:2],np.nan)
    if np.isfinite(data[:,0]).sum()<5:
        return None
    return View(c,t,data[:,0],data[:,1],data[:,2].astype(bool),frame['view'])


def project(diameters, pose):
    f,d = np.asarray(diameters).T
    return np.sqrt(f**2*pose.cosine2 + d**2*(1-pose.cosine2))/pose.foreshortening


def robust_fit(c,w,weight):
    """Fit squared diameters by IRLS. Refuse rank-deficient or unsupported slices."""
    valid = np.isfinite(c)&np.isfinite(w)&(weight>0)
    if valid.sum()<3:
        return None
    c,w,weight=c[valid],w[valid],weight[valid]
    if c.min()>.25 or c.max()<.75:
        return None
    design=np.column_stack((c,1.-c))
    weights=weight.copy()
    for _ in range(7):
        lhs=(design.T*weights)@design
        if np.linalg.cond(lhs)>100:
            return None
        squared=np.linalg.solve(lhs, (design.T*weights)@(w*w))
        if np.min(squared)<=0:
            return None
        residual=np.abs(np.sqrt(design@squared)-w)
        weights=weight*np.minimum(1.,.035/np.maximum(residual,1e-9))
    result = np.sqrt(squared)
    if np.any(result<.15) or np.any(result>1.18):
        return None
    return result


def reconstruct(views, mode='canonical'):
    """Return the nine transverse/depth diameter pairs, or abstain."""
    if mode not in ('canonical','binned','raw','snap'):
        raise ValueError('Unknown shape method')
    if mode=='binned':
        views=[v for v in views if v.bin in ('front','side')]
    if len(views)<3 or not {'front','side'} <= {v.bin for v in views}:
        return None
    c=np.stack([v.cosine2 for v in views])
    tilt=np.array([v.foreshortening for v in views])[:,None]
    if mode=='binned':
        c=np.broadcast_to(np.array([float(v.bin=='front') for v in views])[:,None],c.shape)
        tilt=np.ones_like(tilt)
    if mode=='snap':
        c=(c>=.5).astype(float)
    if mode=='raw':
        widths=np.stack([v.raw for v in views])
        weights=np.ones_like(widths)
    else:
        widths=np.stack([v.width for v in views])
        weights=np.where(np.stack([v.resolved for v in views]),1.,.18)
    fit=[robust_fit(a,w,q) for a,w,q in zip(c.T,(widths*tilt).T,weights.T,strict=True)]
    if any(x is None for x in fit):
        return None
    return np.stack(fit)


def frontal(views):
    x=[v.width for v in views if v.bin=='front']
    if len(x)<2 or not np.isfinite(x).any(axis=0).all():
        return None
    return np.nanmedian(x,axis=0)


def validate(d):
    d=np.asarray(d,float)
    if d.shape!=(len(LEVELS),2) or not np.isfinite(d).all() or np.min(d)<=0:
        raise ValueError('Invalid 3D sections')
    return d


def circumference(d):
    high,low=d.max(1),d.min(1)
    return 2*high*ellipe(1-(low/high)**2)


def volume(d):
    """Exact volume for linear interpolation of both full diameters between rings."""
    a,b=d[:-1],d[1:]
    mid=(a+b)/2
    return float(np.pi/24*np.diff(LEVELS)@(a.prod(1)+4*mid.prod(1)+b.prod(1)))


def features(d):
    d=validate(d)
    perimeter=circumference(d)
    w,h=perimeter[WAIST].mean(),perimeter[HIP].mean()
    depth=d[:,1]/d[:,0]
    return np.array([w,h,w/h,depth[WAIST].mean(),depth[HIP].mean(),volume(d)])


def mesh(d,steps=64):
    """Watertight 3D triangular loft in relative units. Two end caps close the observed span."""
    d=validate(d)
    if not isinstance(steps,int) or steps<8:
        raise ValueError('Insufficient angular sampling')
    phi=np.arange(steps)*(2*np.pi/steps)
    x=d[:,0,None]*np.cos(phi)/2
    z=d[:,1,None]*np.sin(phi)/2
    y=np.broadcast_to(LEVELS[:,None],x.shape)
    vertices=np.stack([x,y,z],axis=-1).reshape(-1,3)
    n=len(vertices)
    vertices=np.vstack([vertices,[0,LEVELS[0],0],[0,LEVELS[-1],0]])
    faces=[]
    for i in range(steps):
        j=(i+1)%steps
        faces.extend([(n,i,j),(n+1,n-steps+j,n-steps+i)])
        for k in range(0,n-steps,steps):
            a,b=k+i,k+j
            faces.extend([(a,a+steps,b),(b,a+steps,b+steps)])
    return vertices,np.array(faces,int)
