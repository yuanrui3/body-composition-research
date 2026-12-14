"""Fixed participant-level ridge model. No photographic pixels are serialized."""
import numpy as np

def metadata(age,female,height_cm,weight_kg):
    a,s,h,w=map(np.atleast_1d,(age,female,height_cm,weight_kg))
    b=w/(.01*h)**2
    z=np.c_[a,h,w,b,b*b]
    return np.c_[s,z,z*s[:,None]]

def fit(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('non-finite training input')
    center=x.mean(0)
    sigma=x.std(0)
    sigma[sigma<1e-10]=1.
    z=(x-center)/sigma
    beta=np.linalg.solve(z.T@z+.03*len(y)*np.eye(x.shape[1]),z.T@(y-y.mean()))
    return dict(n=len(y),center=center.tolist(),scale=sigma.tolist(),coef=beta.tolist(),
                intercept=float(y.mean()),low=x.min(0).tolist(),high=x.max(0).tolist())

def apply(model,x):
    x=np.atleast_2d(np.asarray(x,float))
    if x.ndim!=2 or x.shape[1]!=len(model['center']) or not np.isfinite(x).all():
        raise ValueError('invalid features')
    return ((x-model['center'])/model['scale'])@model['coef']+model['intercept']

def supported(model,x):
    return bool(np.all((x>=np.asarray(model['low'])) & (x<=np.asarray(model['high']))))
