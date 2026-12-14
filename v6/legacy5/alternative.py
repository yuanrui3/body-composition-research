"""Post hoc dark sportswear experiment. Not appropriate for exposed torso video."""
import numpy as np
from scipy.ndimage import median_filter
from torso import broad, foreground

def clothing_row(im,o):
    # Restrict to contiguous dark fabric. The raw silhouette often joins arms.
    # Shoulder normalization is unchanged. Do not use identity or target.
    s=o.span
    y=np.rint(o.y+np.linspace(.41,1.21,33)*s).astype(int)
    x=round(o.x)
    raw=im[y].astype(float).mean(-1)
    center=np.median(raw[:,x-2:x+3],axis=1)
    if np.percentile(center,90)>74:return None
    threshold=np.minimum(center+40,96)
    inside=median_filter(raw,(1,3))<threshold[:,None]
    return profile(inside,x,s,True)

def profile(inside,x,s,strict=False):
    left=np.argmax(~inside[:,:x][:,::-1],axis=1)
    right=np.argmax(~inside[:,x:],axis=1)
    widths=(left+right)/s
    if strict and np.mean((widths>.28)&(widths<1.06))<.9:return None
    return np.array([np.median(w) for w in np.array_split(widths,6)])

def clothing(frames,good):
    profiles=[clothing_row(frames[o.i],o) for o in broad(good)]
    rows=[p for p in profiles if p is not None]
    if len(rows)<3:return None
    z=np.median(rows,axis=0)
    return z if z.min()>.28 and z.max()<1.06 else None

def inputs(profile):
    # Keep the six-column comparison and an explicitly simple taper model.
    p=np.atleast_2d(profile)
    waist=p[:,1:4].min(axis=1)
    hip=p[:,4:].max(axis=1)
    return np.c_[waist/hip,waist/p[:,0]]

def matched_control(frames,good):
    # Hold frames, band positions, column count and smoothing fixed. Use all
    # foreground colours in place of the narrow dark clothing intensity gate.
    rows=[]
    for o in broad(good):
        if clothing_row(frames[o.i],o) is None:continue
        y=np.rint(o.y+np.linspace(.41,1.21,33)*o.span).astype(int)
        inside=median_filter(foreground(frames[o.i])[y].astype('uint8'),(1,3))>0
        rows.append(profile(inside,round(o.x),o.span))
    return np.median(rows,axis=0)

def supplied_parts(torso,good):
    """Research transfer only. Equivalent geometry from user-supplied torso masks."""
    z=[]
    for o in broad(good):
        y=np.rint(o.y+np.linspace(.41,1.21,33)*o.span).astype(int)
        inside=median_filter(torso[o.i,y].astype('uint8'),(1,3))>0
        vals=profile(inside,round(o.x),o.span,True)
        if vals is not None:z.append(vals)
    if len(z)<3:return None
    widths=np.median(z,axis=0)
    return widths if widths.min()>.28 and widths.max()<1.06 else None
