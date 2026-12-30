"""Stabilize v24's final output across poses without sharing frames at test time."""
from pathlib import Path
import hashlib,sys
import numpy as np
from scipy.linalg import cho_factor,cho_solve
ROOT=Path(__file__).resolve().parents[1]
PRIVATE=ROOT/'rerun_v25'
sys.path.insert(0,str(ROOT/'v24'))
import model24 as prev

def fit(parent,bags,augment=None):
    n=len(bags)
    if n<12 or any(len(b)<2 for b in bags):
        raise ValueError('Expected multiple frames per training adult')
    means=np.stack([b.mean(0) for b in bags])
    if augment is not None and augment.shape!=(n,5,*means.shape[1:]):
        raise ValueError('Expected five matched training transforms')
    center=means.mean(0)
    scale=np.maximum(np.sqrt(((means-center)**2).sum(2).mean(0)*means.shape[1]),1e-8)
    x=[np.sqrt(3.)*(means-center)]
    y=[np.zeros(n)]
    for i,b in enumerate(bags):
        if not np.isfinite(b).all():
            raise ValueError('Nonfinite frame')
        p=np.array([prev.raw(parent,f)[1] for f in b])
        factor=np.sqrt(1.5/len(b))
        x.append(factor*(b-means[i]))
        y.append(factor*(p.mean()-p))
        if augment is not None:
            other=np.array([prev.raw(parent,f)[1] for f in augment[i]])
            x.append(np.sqrt(.10/5)*(augment[i]-b[0]))
            y.append(np.sqrt(.10/5)*(p[0]-other))
    z=(np.concatenate(x)/scale[:,None]).reshape(-1,means[0].size)
    gram=z @ z.T+n*.002*np.eye(len(z))
    coef=z.T @ cho_solve(cho_factor(gram),np.concatenate(y))
    beta=coef.reshape(center.shape)/scale[:,None]
    return dict(beta=beta,bias=float(-(center*beta).sum()))


def raw(parent,w,x):
    return prev.raw(parent,x)[1]+prev.M.raw(w,x)


def decision(parent,w,views):
    before=prev.decision(parent,views)
    out=dict(status=before['status'],v25=None,field_validated=False)
    if before['v24'] is None:
        return out
    pick=np.linspace(0,len(views)-1,min(len(views),4)).round().astype(int)
    x=prev.base.transform(np.asarray(views)[pick],parent[0]['bases']).mean(0)
    q=raw(parent,w,x)
    lo,hi=parent[0]['bounds']
    if not lo<=q<=hi:
        return dict(out,status='range')
    return dict(out,v25=q)


def fingerprint(parent):
    h=hashlib.sha256(prev.prior.fingerprint(parent[0]).encode())
    for w in parent[1:]:
        for k in sorted(w):
            h.update(np.asarray(w[k],dtype='<f8').tobytes())
    return h.hexdigest()


def save(parent,w,path=PRIVATE/'model.npz'):
    np.savez(path,**w,schema='v25-1',field_validated=False,parent=fingerprint(parent))


def load(path=PRIVATE/'model.npz'):
    parent=prev.load()
    with np.load(path,allow_pickle=False) as d:
        if d['schema']!='v25-1' or d['field_validated'] or d['parent']!=fingerprint(parent):
            raise ValueError('Incompatible model')
        w={k:d[k] for k in ('beta','bias')}
    if w['beta'].shape!=(6,1024) or w['bias'].shape!=() or not all(np.isfinite(a).all() for a in w.values()):
        raise ValueError('Invalid weights')
    return parent,w
