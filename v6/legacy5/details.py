"""Exploratory arm texture probes for this studio only. No anatomical classifier."""
import numpy as np
from scipy import ndimage as ndi
from PIL import Image
from torso import DEFAULT_CROP

def arm_patch(img,obs,sign,*,native=False):
    # Registered native center crop in decode.py. Restrict analysis to a strip
    # under the sleeves, before the hands. Detect edges against dark clothing
    # and pale backdrop here only. This colour gate must be audited on new data.
    x=(DEFAULT_CROP[0]+obs.x)*10-1360
    y=(DEFAULT_CROP[1]+obs.y)*10-680
    s=obs.span*10
    a,b=sorted((int(x+sign*.23*s),int(x+sign*.695*s)))
    top,bot=round(y+.50*s),round(y+.86*s)
    if a<0 or b>img.shape[1] or top<0 or bot>img.shape[0]:return None
    im=img[top:bot,a:b]
    r,g,u=np.moveaxis(im.astype(np.int16),-1,0)
    # Spatial support only. No pixel from head or hand is required.
    cand=(r>g+6)&(r>u+5)&(g>32)&(r<248)
    ix=np.arange(b-a)
    left=np.argmax(cand,axis=1)
    right=len(ix)-np.argmax(cand[:,::-1],axis=1)
    w=right-left
    ok=(w>.072*s)&(w<.265*s)&(cand.sum(axis=1)>.87*w)&(left>0)&(right<len(ix))
    if ok.mean()<.8:return None
    cy=np.arange(len(im))
    center=np.interp(cy,cy[ok],(.5*(left+right))[ok])
    center=ndi.median_filter(center,size=9)
    if np.max(abs(np.diff(center)))>.03*s:return None
    rad=int(.30*np.percentile(w[ok],20))
    if rad<9:return None
    xx=np.rint(center).astype(int)[:,None]+np.arange(-rad,rad)[None,:]
    if xx.min()<0 or xx.max()>=len(ix):return None
    patch=im[cy[:,None],xx]
    if cand[cy[:,None],xx].mean()<.985:return None
    if native:return patch
    return np.asarray(Image.fromarray(patch).resize((40,128),Image.Resampling.BILINEAR))

def signals(patch):
    """Two elongated valley contrasts, two shading contrasts, two nuisance terms."""
    r,g,b=np.moveaxis(patch.astype(float),2,0)
    chroma=(r-g)/np.maximum(r+g,30)
    lum=np.log(1.+.299*r+.587*g+.114*b)
    def ridge(z,s):
        # Hessian curvature across a dark line minus absolute curvature along it.
        d=lambda o:ndi.gaussian_filter(z,s,order=o)*s*s
        a,c,h=d((2,0)),d((0,2)),d((1,1))
        gap=np.hypot(a-c,2*h)
        v=np.maximum(0,.5*(a+c+gap-np.abs(a+c-gap)))
        return np.percentile(v[7:-7,6:-6],95)
    def band(z,s,t):
        return np.std((ndi.gaussian_filter(z,s)-ndi.gaussian_filter(z,t))[7:-7,6:-6])
    return np.array([ridge(chroma,1.3),ridge(chroma,2.6),band(lum,2,6),
                     band(lum,6,14),lum.mean(),chroma.mean()])

def soft(patch):
    image=Image.fromarray(patch)
    return np.asarray(image.resize((10,32),Image.Resampling.BOX).resize((40,128),Image.Resampling.BILINEAR))

def patches(good,hi,*,native=False):
    if len(good)<6:return
    threshold=np.percentile([o.span for o in good],50)
    for o in good:
        if o.i%3 or o.span<threshold:continue
        for side in (-1,1):
            patch=arm_patch(hi[o.i//3],o,side,native=native)
            if patch is not None:yield o.i,patch

def probes(good,hi):
    found=list(patches(good,hi))
    nf=len(set(i for i,p in found))
    row=dict(frames=nf,patches=len(found))
    if nf>=2 and len(found)>=3:
        for label,fn in [('native',lambda p:p),('soft',soft)]:
            row[label]=np.median([signals(fn(p)) for i,p in found],axis=0).tolist()
    return row
