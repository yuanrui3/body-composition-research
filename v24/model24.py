"""V21 ranking with a within-person variance penalty, followed by v22 calibration."""
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import cho_factor,cho_solve

ROOT=Path(__file__).resolve().parents[1]
PRIVATE=ROOT/'rerun_v24'
sys.path[:0]=[str(ROOT/'v22'),str(ROOT/'v23')]
import model22 as prior
base=prior.base
M=base.M
PENALTY=.25


def fit(bags,y,penalty=PENALTY):
    """Solve in the row space of the penalized person means."""
    y=np.asarray(y,float)
    n=len(bags)
    if (n<12 or y.shape!=(n,) or not np.isfinite(y).all() or y.std()<1e-8
            or not np.isfinite(penalty) or penalty<0 or any(len(b)<2 for b in bags)):
        raise ValueError('Invalid training set')
    x=np.stack([b.mean(0) for b in bags])
    if x.ndim!=3 or not np.isfinite(x).all():
        raise ValueError('Incomplete features')
    center=x.mean(0)
    scale=np.maximum(np.sqrt(np.mean(np.sum((x-center)**2,axis=2),axis=0)*x.shape[1]),1e-8)
    z=((x-center)/scale[:,None]).reshape(n,-1)
    # H = I + lambda * D.T D / (n * 0.004). D gives each person unit total weight.
    # Z H^-1 Z.T is the training Gram matrix after absorbing the variance penalty.
    dual=z
    if penalty:
        d=np.vstack([((b-avg)/scale[:,None]).reshape(len(b),-1)/np.sqrt(len(b))
                     for b,avg in zip(bags,x)])
        gram=d @ d.T+(.004*n/penalty)*np.eye(len(d))
        dual=z-cho_solve(cho_factor(gram),d @ z.T).T @ d
    val,u=np.linalg.eigh(z @ dual.T)
    keep=val>1e-10
    if not keep.any():
        raise ValueError('No training variation')
    u,s=u[:,keep],np.sqrt(val[keep])
    opt=minimize(M.objective,np.zeros(len(s)),args=(u*s,(y-y.mean())/y.std(),M.pairs(y)),
                 method='L-BFGS-B',jac=True,options={'ftol':1e-12,'maxiter':300})
    if not opt.success:
        raise RuntimeError(opt.message)
    beta=((u @ (opt.x/s)) @ dual).reshape(center.shape)*y.std()/scale[:,None]
    return dict(beta=beta,bias=float(y.mean()-(beta*center).sum()))


def raw(model,x):
    parent,head,correction=model
    return prior.raw_pair(head,correction,x)


def decision(model,views):
    parent,head,_=model
    out=dict(status='need_views',v24=None,field_validated=False)
    if len(views)<2:
        return out
    a=np.asarray(views,float)
    if a.ndim!=3 or a.shape[1:]!=(6,1024) or not np.isfinite(a).all():
        return dict(out,status='regions')
    if len({i.tobytes() for i in a})!=len(a):
        return dict(out,status='duplicate')
    before,status=base.compare(parent,a)
    if before is None:
        return dict(out,status=status)
    pick=np.linspace(0,len(a)-1,min(4,len(a))).round().astype(int)
    p,q=raw(model,base.transform(a[pick],parent['bases']).mean(0))
    lo,hi=parent['bounds']
    if not (lo<=p<=hi and lo<=q<=hi):
        return dict(out,status='range')
    return dict(out,status='supported',v24=q)


def save(model,path=PRIVATE/'model.npz'):
    parent,head,correction=model
    np.savez(path,schema='v24-1',fingerprint=prior.fingerprint(parent),penalty=PENALTY,
             field_validated=False,**head,**correction)


def load(path=PRIVATE/'model.npz'):
    parent=base.load(ROOT/'rerun_v21/cpu/full.npz')
    with np.load(path,allow_pickle=False) as data:
        if (data['schema']!='v24-1' or data['fingerprint']!=prior.fingerprint(parent)
                or data['field_validated'] or data['penalty']!=PENALTY):
            raise ValueError('Incompatible model')
        shapes=dict(beta=(6,1024),bias=(),center=(6,1024),scale=(6,),location=(),spread=(),coef=(6146,))
        w={k:data[k] for k in shapes}
        if (any(w[k].shape!=shape or not np.isfinite(w[k]).all() for k,shape in shapes.items())
                or np.any(w['scale']<=0) or w['spread']<=0):
            raise ValueError('Invalid model')
    return parent,{k:w.pop(k) for k in ('beta','bias')},w
