"""Torso features for upright subjects. No whole-body detection or face landmarks."""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage as ndi

BANDS = np.array([.32, .49, .66, .83, 1., 1.17])
DEFAULT_CROP = (96, 38, 288, 152)  # x0,y0,x1,y1, fixed camera in 384x216
MIN_FRAMES = 6

@dataclass
class Observation:
    i: int
    x: float
    y: int
    span: float
    profile: np.ndarray

def foreground(im):
    """For simple backgrounds only. Allow contact at top and bottom."""
    if im.ndim != 3 or im.shape[-1]!=3 or min(im.shape[:2])<48:return None
    h,w=im.shape[:2]
    d=max(3,w//10)
    left,right=(np.median(s,axis=1) for s in (im[:,:d],im[:,-d:]))
    t=np.clip((np.arange(w)-d*.5)/(w-d),0,1)[None,:,None]
    bg=left[:,None,:]*(1-t)+right[:,None,:]*t
    raw=np.max(np.abs(im-bg),axis=-1)>30
    if max(raw[:,:d].mean(),raw[:,-d:].mean())>.12:return None
    return raw

def widths(mask):
    w=mask.shape[1]
    left=mask.argmax(axis=1)
    right=w-mask[:,::-1].argmax(axis=1)
    return left,right,np.where(mask.any(1),right-left,0)

def observe(mask,i=0):
    if mask is None or mask.ndim!=2 or min(mask.shape)<48:return None
    h,w=mask.shape
    # Close one-pixel holes only for tracking the main component.
    smooth=ndi.binary_closing(np.pad(mask,1,mode='edge'))[1:-1,1:-1]
    labels,n=ndi.label(smooth)
    if not n:return None
    area=np.bincount(labels.ravel())[1:]
    if n>1 and np.partition(area,-2)[-2]>.35*area.max():return None
    body=labels==(1+area.argmax())
    left,right,span=widths(body)
    s=ndi.median_filter(span,size=3)
    # Detect abrupt neck-to-shoulder widening near the top. Require visible neck
    # and stable outer shoulders below it. No origin at the head or feet.
    limit=int(.46*h)
    scale=float(np.percentile(s[:int(.58*h)],93))
    if scale<24 or scale>.90*w:return None
    neck=max(3,round(.12*scale))
    candidates=np.flatnonzero((s[:limit]>=.78*scale)&(np.arange(limit)>=neck))
    if not len(candidates):return None
    y=int(candidates[0])
    earlier=s[max(0,y-2*neck):y-neck//2]
    if not len(earlier) or not .12*scale<=np.median(earlier)<=.72*scale:return None
    shoulder=slice(y+round(.07*scale),y+round(.24*scale)+1)
    a=float(np.median(s[shoulder]))
    if a<24 or not .8*scale<=a<=1.18*scale:return None
    if y+1.24*a>=h:return None
    cx=float(np.median((left[shoulder]+right[shoulder])/2))
    track=slice(y,y+round(1.23*a)+1)
    if left[track].min()<2 or right[track].max()>w-2:return None
    if np.max(np.abs(.5*(left[track]+right[track])-cx))>.32*a:return None
    # The raw central run ignores detached arms. Preserve narrow arm gaps.
    raw=mask & body
    def center_width(row):
        mid=int((left[row]+right[row])//2)
        pix=raw[row]
        if not pix[mid]:return 0
        j=np.flatnonzero(~pix[:mid])
        k=np.flatnonzero(~pix[mid:])
        return (mid+int(k[0])-(int(j[-1])+1)) if j.size and k.size else 0
    ix=np.rint(y+a*(BANDS[:,None]+np.linspace(-.05,.05,5))).astype(int)
    unique,inverse=np.unique(ix.ravel(),return_inverse=True)
    runs=np.array([center_width(r) for r in unique])[inverse].reshape(ix.shape)
    profile=np.median(runs,axis=1)/a
    if np.min(profile)<.27 or np.max(profile)>1.40:return None
    return Observation(i,cx,y,a,profile)

def observations(frames,mask_input=False):
    good=[]
    for i,im in enumerate(frames):
        if not .15<=i/len(frames)<=.85:continue
        obs=observe(im.astype(bool) if mask_input else foreground(im),i)
        if obs is not None:good.append(obs)
    return good

def broad(good):
    if len(good)<MIN_FRAMES:return []
    return sorted(good,key=lambda o:-o.span)[:max(3,int(np.ceil(len(good)*.30)))]

def summarize(good):
    use=broad(good)
    if not use:return None
    return np.median(np.stack([o.profile for o in use]),axis=0)

def crop_frames(images,box=DEFAULT_CROP):
    x,y,x2,y2=box
    if not (0<=x<x2<=images.shape[2] and 0<=y<y2<=images.shape[1]):
        raise ValueError('crop outside video')
    return images[:,y:y2,x:x2]
