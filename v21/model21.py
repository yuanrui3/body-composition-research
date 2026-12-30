"""V21 uses a learned projection per region and the v20 regression loss."""
import numpy as np
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'v20'))
import model20 as M


def normalize(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)


def project(x,basis):
    x=np.asarray(x,dtype=float)
    b=np.asarray(basis,dtype=float)
    if x.shape[-1]!=b.shape[-1] or b.ndim!=2 or not np.isfinite(b).all():
        raise ValueError('Invalid projection dimensions')
    return normalize(x-.9*((x @ b.T) @ b))


def transform(a,bases):
    if a.shape[-2]!=len(bases): raise ValueError('Missing region')
    return np.stack([project(a[...,j,:],b) for j,b in enumerate(bases)],axis=-2)


def rule(rows):
    if len(rows)<12 or not np.isfinite(rows).all():
        raise ValueError('Invalid training reference')
    d=normalize(rows.mean(0))
    return d,float((rows @ d).min())


def matches(x,reference):
    d,cut=reference
    return (x @ d)>=cut


def fit(rows,y,bases,styles,bounds):
    w=M.fit(rows,y)
    w['schema']='v21-domain-1'
    w['bases']=bases
    w['bounds']=bounds
    w['direction'],w['min_sim']=rule(rows[:,0])
    w['diagnostic']=[rule(project(styles[:,0,k],bases[0])) for k in range(5)]
    return w


def support(w,torso):
    return matches(torso,(w['direction'],w['min_sim']))


def expanded(w,torso):
    return support(w,torso)|np.any([matches(torso,r) for r in w['diagnostic']],axis=0)


def compare(w,views):
    if len(views)<2: return None,'need_views'
    x=np.asarray(views)
    if x.ndim!=3 or x.shape[1:]!=(6,1024) or not np.isfinite(x).all():
        return None,'regions'
    return M.compare(w,transform(x,w['bases']))


def save(path,w):
    keys=('beta','bias','bases','bounds','direction','min_sim','schema','field_validated')
    np.savez(path,**{k:w[k] for k in keys},
             extra_dir=np.stack([r[0] for r in w['diagnostic']]),
             extra_min=np.array([r[1] for r in w['diagnostic']]))


def load(path):
    with np.load(path,allow_pickle=False) as d:
        w=dict(d)
    n=len(w['bases'])
    if (str(w['schema'])!='v21-domain-1' or bool(w['field_validated']) or n not in (1,6)
        or w['bases'].shape!=(n,24,1024) or w['beta'].shape!=(n,1024)
        or w['direction'].shape!=(1024,) or w['extra_dir'].shape!=(5,1024)
        or w['extra_min'].shape!=(5,) or w['bounds'].shape!=(2,)
        or any(not np.isfinite(v).all() for k,v in w.items() if k!='schema')):
        raise ValueError('Invalid v21 model')
    w['diagnostic']=list(zip(w.pop('extra_dir'),w.pop('extra_min')))
    return w
