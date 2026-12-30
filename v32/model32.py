"""Offline v32 multi-view readout. The default path needs neither Gemini nor records."""
import numpy as np

def view_weight(n):
    """At most four contributing observations affect the mixture weight."""
    return .15+.10*(np.clip(n,1,4)-1)

def fuse(local,external,n):
    if not np.isfinite(external) or not np.isfinite(local) or n<1:return np.nan
    weight=(.20+.13*(min(n,4)-1))*min(1.,6./max(.01,abs(external-local)))
    return local+weight*(external-local)

def descriptor(h,frames):
    a=np.asarray(frames,dtype=float)
    if a.ndim!=3 or a.shape[1:]!=(5,1031) or not len(a) or not np.isfinite(a).all():
        raise ValueError('Invalid evidence')
    a=a[np.rint(np.linspace(0,len(a)-1,min(len(a),4))).astype(int)]
    visible=a[:,:,0]>0
    count=visible.sum(0)
    weights=visible[:,:,None]/np.maximum(1,count)[None,:,None]
    rgb=(a[:,:,7:]-h['center'])/h['scale'][None,:,None]
    rgb=(rgb*weights).sum(0)/np.sqrt(max(1,(count>0).sum()))
    g=np.clip((a[:,:,1:7]-h['geom'])/h['std'],-3,3)
    mean=(g*weights).sum(0)
    spread=np.sqrt((((g-mean)**2)*weights).sum(0))
    return np.r_[rgb.ravel(),.20*mean.ravel()/np.sqrt(30),
                 .10*spread.ravel()/np.sqrt(30),.08*visible.mean(0)]

def ridge(x,y,w):
    if len(x)<20 or np.any(w<=0) or not all(np.isfinite(t).all() for t in (x,y,w)):
        raise ValueError('Invalid training data')
    center=np.average(x,axis=0,weights=w)
    mu=np.average(y,weights=w)
    z=(x-center)*np.sqrt(w[:,None])
    beta=z.T @ np.linalg.solve(z @ z.T+len(x)*.004*np.eye(len(x)),(y-mu)*np.sqrt(w))
    return beta,mu-center @ beta

def fit(x,y,women,limb):
    """Women and limb mass are training annotations only."""
    cutoff=np.median(limb[women])
    muscular=women&(limb>cutoff)
    lean=y<np.where(women,20,12)
    # Use relative muscle excess within the recorded groups during fitting.
    relative=np.zeros_like(limb)
    for ix in (women,~women):
        mid=np.median(limb[ix])
        relative[ix]=(limb[ix]-mid)/max(.1,limb[ix].std())
    weights=np.where(lean,5.,1.)
    fits=[ridge(x,y,np.ones(len(x))),ridge(x,y,weights),
          ridge(x,y,weights*np.where(muscular,3.,1.)),ridge(x,relative,np.ones(len(x)))]
    return dict(beta=np.stack([r[0] for r in fits],axis=1),bias=np.array([r[1] for r in fits]))

def readout(h,head,frames,v31,calibrated):
    if not len(frames) or not np.isfinite(v31+calibrated):return np.full(5,np.nan)
    x=descriptor(h,frames)
    multi,tail,special,relative=x @ head['beta']+head['bias']
    # Extra influence only when the image-based muscle readout is high.
    strength=np.clip(.5+.4*relative,0.,1.)
    delta=strength*np.clip(special-tail,-1.5,1.5)
    def mix(p,w):
        return calibrated+w*np.clip(p-calibrated,-6.,6.)
    w=view_weight(len(frames))
    return np.clip([mix(multi,w),mix(tail,w),mix(tail+delta,.30),
                    mix(tail+delta,w),mix(tail+delta,w)-mix(tail,w)],
                   [*([h['bounds'][0]]*4),-2.],[*([h['bounds'][1]]*4),2.])
