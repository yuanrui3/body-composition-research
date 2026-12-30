"""Local research comparator over an unchanged Torso v29 evidence row."""
import numpy as np

def features(h,rows):
    a=np.asarray(rows,float)
    visible=a[...,0]>0
    denom=np.sqrt(np.maximum(visible.sum(-1,keepdims=True),1))
    g=np.clip((a[...,1:7]-h['geom'])/h['std'],-3,3)
    g*=visible[...,None]
    shape=np.concatenate([g.reshape((*a.shape[:-2],30))/np.sqrt(30),visible*.1],axis=-1)
    b=(a[...,7:]-h['center'])/h['scale'][:,None]
    b*=visible[...,None]/denom[...,None]
    return b.reshape((*a.shape[:-2],-1)),shape

def ridge(x,y,alpha):
    x,y=np.asarray(x,float),np.asarray(y,float)
    if x.ndim!=2 or len(x)<20 or y.shape!=(len(x),) or alpha<=0 or not (
            np.isfinite(x).all() and np.isfinite(y).all()):raise ValueError('Invalid ridge inputs')
    z=x-x.mean(0)
    beta=z.T @ np.linalg.solve(z @ z.T+len(x)*alpha*np.eye(len(x)),y-y.mean())
    return beta,y.mean()-x.mean(0)@beta

def fit(h,rows,y):
    rgb,geo=features(h,rows)
    out={}
    for name,x,penalty in [('rgb',rgb,.004),('geo',geo,.03)]:
        out[name],out[name+'_bias']=ridge(x,y,penalty)
    return out

def predict(h,head,row,p):
    if not np.isfinite(p) or not row[0,0] or not (row[2,0] or row[3,0]):
        return np.full(3,np.nan)
    rgb,geo=features(h,row)
    a=float(rgb @ head['rgb']+head['rgb_bias'])
    b=float(geo @ head['geo']+head['geo_bias'])
    combined=p+.25*np.clip(a-p,-5,5)+.15*np.clip(b-p,-5,5)
    return np.clip([a,b,combined],*h['bounds'])
