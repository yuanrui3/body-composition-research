"""v16 forearm appearance diagnostics. Never estimate anatomy from a patch."""
from pathlib import Path
import json
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import expit

WEIGHTS = Path(__file__).with_name('vessels.json')
SIZE = (12,40)
SCHEMA = 'v16-arm-rgb-1'


def vessel_map(rgb):
    # Fixed pixel scales on a small aligned patch or downsampled forearm.
    r,g,b = np.moveaxis(np.log(rgb.astype(float)+8),-1,0)
    parts=[]
    for z in (r-g,r-b,(r+g+b)/3):
        for s in (.7,1.4):
            a=gaussian_filter(z,s)
            yy=gaussian_filter(z,s,(2,0))*s*s
            xx=gaussian_filter(z,s,(0,2))*s*s
            xy=gaussian_filter(z,s,(1,1))*s*s
            # Remove the DC term in the discrete second derivatives.
            dc=gaussian_filter(np.ones_like(z),s,(2,0))*s*s
            xx-=a*dc
            yy-=a*dc
            gap=np.hypot(xx-yy,2*xy)
            parts.extend((a-gaussian_filter(z,2.5*s),xx+yy,gap,
                          np.maximum(0,(xx+yy+gap-abs(xx+yy-gap))*.5)))
    return np.stack(parts,axis=-1)


def load():
    m=json.loads(WEIGHTS.read_text())
    if m['schema']!=SCHEMA or m['field_validated'] is not False:
        raise ValueError('Unexpected appearance weights')
    for k in ('center','scale','coef'):
        m[k]=np.asarray(m[k],float)
        if m[k].shape!=(24,) or not np.isfinite(m[k]).all():
            raise ValueError('Invalid feature model')
    if np.any(m['scale']<=0) or not np.isfinite(m['bias']):
        raise ValueError('Invalid feature scaling')
    return m


def response(x,m):
    z=np.clip((x-m['center'])/m['scale'],-5,5)
    return expit(z @ m['coef']+m['bias'])


def patches(rgb, detection):
    """Sample aligned, narrow forearm interiors. Alignment adds no resolution."""
    if detection is None:
        return
    k,mask,det,conf=detection
    if min(conf,det)<.72 or not np.isfinite(k).all() or not np.isfinite(mask).all():
        return
    torso=np.linalg.norm(k[11:13,:2].mean(0)-k[23:25,:2].mean(0))
    if torso<80:
        return
    for side in (0,1):
        a,b=k[[13+side,15+side]]
        if min(a[2:].min(),b[2:].min())<.75:
            continue
        axis=b[:2]-a[:2]
        length=np.linalg.norm(axis)
        if length<46 or not .29<=length/torso<=.85:
            continue
        # Small landmark errors can place one edge outside the arm.
        # Prefer the widest centered strip, allowing at most a 4% offset.
        grid=None
        for radius in (.09,.065):
            u,v=np.meshgrid(np.linspace(-radius,radius,SIZE[0]),np.linspace(.14,.78,SIZE[1]))
            for offset in (0.,-.02,.02,-.04,.04):
                points=a[:2]+axis*v[...,None]+np.array([-axis[1],axis[0]])*(u[...,None]+offset)
                points=points.astype('float32')
                support=cv2.remap(mask,points,None,cv2.INTER_LINEAR,borderValue=-1)
                if np.mean(support>=.61)>=.97 and support.min()>=0:
                    grid=points
                    break
            if grid is not None:
                break
        if grid is None:
            continue
        patch=cv2.remap(rgb,grid,None,cv2.INTER_LINEAR)
        lum=patch.mean(2)
        if np.mean((lum<=12)|(lum>=245))>.05 or np.percentile(lum,95)-np.percentile(lum,5)<5:
            continue
        yield patch,float(2*radius*length)


def descriptor(patch,m):
    z=np.log(patch.mean(2)+8)
    y,x=np.mgrid[-1:1:complex(len(z)),-1:1:complex(z.shape[1])]
    design=np.stack([np.ones_like(x),x,y,x*y,x*x,y*y],axis=-1).reshape(-1,6)
    z=z-(design @ np.linalg.lstsq(design,z.ravel(),rcond=None)[0]).reshape(z.shape)
    # Oriented curvature and contrast after removing a smooth lighting field.
    region=np.s_[3:-3,2:-2]
    shading=[]
    for sigma in (1.,2.):
        smooth=gaussian_filter(z,sigma)
        dy,dx=np.gradient(smooth)
        shading.extend((np.std(smooth[region]),sigma*np.std(dx[region]),sigma*np.std(dy[region]),
                        sigma**2*np.std(np.gradient(dx,axis=1)[region])))
    vessels=response(vessel_map(patch),m)[region]
    return np.array([*shading,vessels.mean(),np.quantile(vessels,.90)])


def measure(rgb,detection,model):
    samples=list(patches(rgb,detection))
    if not samples:
        return None
    return np.median([descriptor(a,model) for a,_ in samples],axis=0),[w for _,w in samples]


SHADOW=WEIGHTS.with_name('shadow.json')


def load_shadow():
    w=json.loads(SHADOW.read_text())
    if (w['schema']!='v16-shadow-1' or w['field_validated'] is not False or
            w['apply_to_estimate'] is not False):
        raise ValueError('Unexpected shadow fit')
    return w


def inside(x,m):
    return bool(np.isfinite(x).all() and np.all((x>=m['low']) & (x<=m['high'])))


def shadow(w,features,pooled):
    """Run the paired pilot in isolation. No score can override the primary model."""
    out=dict(frames=len(features),status='need_geometry',
             fullRange=sum(inside(v,w['fits']['012345']['detail']) for v in features))
    if not pooled:
        return out
    key,x,used=pooled
    fit=w['fits'].get(key)
    if not fit or used<2 or not inside(x,fit['shape']):
        return dict(out,status='shape_range')
    m=fit['detail']
    accepted=[v for v in features if inside(v,m)]
    out['inRange']=len(accepted)
    if len(accepted)<2:
        return dict(out,status='texture_range')
    g=fit['shape']
    baseline=w['mean']+float((x-g['center'])/g['scale'] @ g['coef'])
    z=np.clip((np.median(accepted,axis=0)-m['center'])/m['scale'],-3,3)
    delta=float(z @ m['coef'])
    lo,hi=w['bounds']
    if not (lo<=baseline<=hi and lo<=baseline+delta<=hi):
        return dict(out,status='score_range')
    # A paired difference for diagnostics only; no alternative percentage.
    return dict(out,status='compared',delta=round(delta,2))
