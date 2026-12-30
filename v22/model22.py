"""Bounded residual correction to a v21 fit. Prediction uses only image features."""
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'v21'))
import model21 as base

LIMIT=2.
PENALTY=3.
PRIVATE=ROOT/'rerun_v22'


def targets(y,female):
    y,f=np.asarray(y,float),np.asarray(female)
    if f.dtype!=bool or y.ndim!=1 or y.shape!=f.shape or not np.isfinite(y).all():
        raise ValueError('Expected complete reference rows and recorded group')
    return np.where(f&(y<20.),3.,1.)


def design(w,x,scores):
    x,scores=np.asarray(x,float),np.asarray(scores,float)
    if x.ndim!=3 or x.shape[1:]!=w['center'].shape or scores.shape!=(len(x),):
        raise ValueError('Expected complete regions and one score per person')
    z=(x-w['center'])/w['scale'][:,None]
    score=(scores-w['location'])/w['spread']
    a=np.column_stack((np.ones(len(z)),score,z.reshape(len(z),-1)))
    if not np.isfinite(a).all(): raise ValueError('Nonfinite model input')
    return a


def fit(x,p,y,weights):
    x,p,y,weights=[np.asarray(a,float) for a in (x,p,y,weights)]
    n,r,d=x.shape
    if (not all(a.shape==(n,) for a in (p,y,weights)) or n<12 or np.any(weights<=0)
        or not np.isfinite([p,y,weights]).all() or p.std()<1e-6):
        raise ValueError('Invalid residual fit')
    center=x.mean(0)
    scale=np.sqrt(np.mean(np.sum((x-center)**2,axis=2),axis=0)*r)
    w=dict(center=center,scale=np.maximum(scale,1e-8),location=p.mean(),spread=p.std())
    a=design(w,x,p)
    # Weighted ridge, solved in sample space. Store coefficients, never training rows.
    w['coef']=a.T @ np.linalg.solve(a @ a.T+np.diag(PENALTY/weights),y-p)
    return w


def adjust(w,x,scores):
    delta=design(w,x,scores) @ w['coef']
    return np.asarray(scores)+np.clip(delta,-LIMIT,LIMIT)


def raw_pair(v21,w,x):
    score=base.M.raw(v21,x)
    return score,float(adjust(w,x[None],[score])[0])


def decision(v21,w,views):
    if len(views)<2: return dict(status='need_views',v21=None,v22=None)
    a=np.asarray(views)
    if a.ndim!=3 or a.shape[1:]!=(6,1024) or not np.isfinite(a).all():
        return dict(status='regions',v21=None,v22=None)
    if len({np.ascontiguousarray(v).tobytes() for v in a})<len(a):
        return dict(status='duplicate',v21=None,v22=None)
    choose=np.linspace(0,len(a)-1,min(4,len(a))).round().astype(int)
    x=base.transform(a[choose],v21['bases']).mean(0)
    p,q=raw_pair(v21,w,x)
    ok,status=base.compare(v21,a)
    if ok is not None:
        np.testing.assert_allclose(p,ok,atol=1e-6)
        if not v21['bounds'][0]<=q<=v21['bounds'][1]: status='adjusted_range'
    return dict(status=status,v21=ok,v22=q if status=='supported' else None,
                used=len(choose),similarity=float(x[0] @ v21['direction']),minimum=float(v21['min_sim']))


def save(w,v21,path):
    np.savez(path,**w,schema='residual-v22-1',field_validated=False,
             fingerprint=fingerprint(v21))


def fingerprint(v21):
    import hashlib
    h=hashlib.sha256()
    for k in ('beta','bias','bases','direction','min_sim','bounds'):
        h.update(np.asarray(v21[k],dtype='<f8').tobytes())
    return h.hexdigest()


def load(path=PRIVATE/'correction.npz'):
    v=base.load(ROOT/'rerun_v21/cpu/full.npz')
    with np.load(path,allow_pickle=False) as d:
        if (d['schema']!='residual-v22-1' or d['field_validated'] or d['fingerprint']!=fingerprint(v)):
            raise ValueError('Incompatible models')
        w={k:d[k] for k in ('center','scale','location','spread','coef')}
    if (w['center'].shape!=(6,1024) or w['coef'].shape!=(6146,) or w['scale'].shape!=(6,)
        or w['location'].shape!=() or w['spread'].shape!=()
        or not all(np.isfinite(a).all() for a in w.values()) or np.any(w['scale']<=0) or w['spread']<=0):
        raise ValueError('Invalid fit')
    return v,w
