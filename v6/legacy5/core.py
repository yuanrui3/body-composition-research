"""Small, auditable silhouette features and group-disjoint regression utilities."""
import numpy as np
from collections import Counter

def describe(a):
    """Image-only mask descriptor. Assumes an upright, isolated, full-length person."""
    if a.ndim!=2 or min(a.shape)<16 or not a.any(): return None,'empty'
    if a[[0,-1],:].any() or a[:,[0,-1]].any():return None,'edge'
    yy=np.flatnonzero(a.any(axis=1))
    if len(yy)<128 or np.diff(yy).max()>1:return None,'short_or_gap'
    h=len(yy)
    # Longest contiguous run within torso bands. Arms not joined to torso contribute little.
    def run(y):
        row=a[yy[0]+round(y*(h-1))]
        m=np.flatnonzero(np.diff(row,prepend=False,append=False))
        return (m[1::2]-m[::2]).max()/h
    profile=np.array([run(y) for y in np.linspace(.32,.53,43)])
    smooth=np.median(np.lib.stride_tricks.sliding_window_view(profile,3),axis=1)
    # Broad, prespecified bounds reject disconnected/collapsed or merged contours.
    if (smooth<.055).mean()>.2 or np.median(smooth)>.34:return None,'contour'
    # Quality only uses pixel support and abrupt width jumps. No use of outcome or metadata.
    jumps=np.abs(np.diff(smooth))
    score=min(1,h/800)*np.exp(-12*np.percentile(jumps,90)-4*np.max(jumps))
    z=np.array([np.median(smooth[i:i+7]) for i in [0,7,14,21,28,34]])
    return (z,score),None

def aggregate(items):
    """Collapse each orientation, keeping views distinct. items = (descriptor, quality)."""
    rows=sorted(items,key=lambda pair:-pair[1])
    v,q=zip(*rows); v=np.array(v);q=np.asarray(q)
    if (q<=0).any(): raise ValueError('invalid quality')
    return {'best':v[0], 'mean':v.mean(0), 'median':np.median(v,axis=0),
            'weighted':np.average(v,axis=0,weights=q),'q':float(q[0])}

def ridge(x,y,train,test,alpha=.03):
    """Standardize on training rows only. Unpenalized intercept."""
    a,b=x[train],x[test]
    if not len(a) or not len(b) or not np.isfinite(x).all():raise ValueError('invalid fold')
    mu=a.mean(0); sd=a.std(0); sd[sd<1e-10]=1
    z=(a-mu)/sd; y0=y[train].mean(axis=0)
    coef=np.linalg.solve(z.T@z+alpha*len(a)*np.eye(a.shape[1]),z.T@(y[train]-y0))
    return (b-mu)/sd@coef+y0

def oof(x,y,folds,alpha=.03):
    pred=np.zeros_like(y,dtype=float)
    if len(np.unique(folds))<2:raise ValueError('need separate groups')
    for fold in np.unique(folds):
        sel=folds==fold
        pred[sel]=ridge(x,y,~sel,sel,alpha)
    return pred

def metrics(y,p):
    err=p-y
    bias=err.mean(); width=1.96*err.std(ddof=1)
    return dict(n=len(y),mae=float(abs(err).mean()),rmse=float(np.mean(err**2)**.5),
                bias=float(bias),loa=[float(bias-width),float(bias+width)],
                p90=float(np.quantile(abs(err),.9)))

def paired(y,a,b,reps=4000):
    """Delta = MAE(a) minus MAE(b). One fixed prediction pair per person."""
    d=np.abs(a-y)-np.abs(b-y)
    rng=np.random.default_rng(2309)
    means=np.concatenate([d[rng.integers(0,len(d),(min(128,reps-k),len(d)))].mean(1)
                          for k in range(0,reps,128)])
    return dict(delta=float(d.mean()),ci95=np.quantile(means,[.025,.975]).tolist(),
                win=float((d<0).mean()))

def features(front,side,meta):
    # same 6-band descriptors for each view in every arm
    F,S=front['best'],side['best']
    vec={'front':F,'side':S,'front_repeat':front['mean'],'side_repeat':side['mean'],
         'pair':np.c_[F,S],'four':np.c_[front['mean'],side['mean']],
         'weighted':np.c_[front['weighted'],side['weighted']]}
    if 'first' in front:vec.update(first_front=front['first'],first_side=side['first'],first_pair=np.c_[front['first'],side['first']])
    if meta is not None:
        vec={k:np.c_[meta,v] for k,v in vec.items()}
        vec['meta']=meta
    return vec

def pack(groups):
    return {k:np.stack([g[k] for g in groups]) for k in groups[0]}

def compare(f,s,meta,y,folds,targets):
    pred={k:oof(v,y,folds) for k,v in features(f,s,meta).items()}
    # Median across single-frame predictions, not an average of labels.
    if 'first' in f and 'second' in f:
        preds=[]
        for g in (f,s):
            both=np.concatenate((g['first'],g['second']))
            if meta is not None:both=np.c_[np.tile(meta,(2,1)),both]
            p=oof(both,np.tile(y,(2,1)),np.tile(folds,2))
            preds.extend(np.split(p,2))
        pred['median_single']=np.median(preds,axis=0)
    out={}
    for j,label in enumerate(targets):
        obs=y[:,j]
        report={k:metrics(obs,p[:,j]) for k,p in pred.items()}
        contrasts=[('pair','front'),('pair','side'),('pair','front_repeat'),
                   ('pair','side_repeat'),('four','pair'),('weighted','pair'),
                   ('four','median_single'),('four','meta'),('pair','meta'),('four','first_pair'),
                   ('first_pair','first_front'),('front_repeat','front'),('first_pair','first_side'),
                   ('first_pair','front_repeat'),('first_pair','side_repeat'),('pair','median_single')]
        out[label]={'methods':report,'contrasts':{a+'-'+b:paired(obs,pred[a][:,j],pred[b][:,j])
                               for a,b in contrasts if a in pred and b in pred}}
    return out
