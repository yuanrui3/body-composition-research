"""Person-balanced ridge on visible regions. No demographic inputs or prior-session state."""
import numpy as np
from scipy.linalg import solve
from regions27 import CACHE,NAMES,G,D,empty
PATH=CACHE/'model.npz'
TIERS=('combined','upper','pelvic')
SHAPE=empty().shape


def quality(model,views):
    """Compare local foreground masks to training geometry, independent of global RGB."""
    a=np.asarray(views,float)
    if a.ndim!=3 or a.shape[1:]!=SHAPE or not np.isfinite(a).all():
        raise ValueError('Invalid region data')
    q=a[...,0]
    g=a[...,1:G+1]
    within=np.abs((g-model['geom'])/model['std'])<=4
    return np.where(within.all(-1)&(q>.085)&(q<=1.001)&model['known'],q,0.)


def pool(a,q):
    # Retain the best few observations per region, favoring highest quality.
    # Cutoff ties receive equal weight to keep the result permutation-invariant.
    w=np.where(q>=np.sort(q,axis=0)[-min(4,len(q))],q**2,0.)
    total=w.sum(0)
    out=np.zeros(a.shape[1:],float)
    out[:,0]=w.max(0)**.5
    out[:,1:]=np.einsum('vr,vrf->rf',w,a[:,:,1:])/np.maximum(1e-12,total[:,None])
    return out,int(np.any(w>0,axis=1).sum())


def tier(flags):
    if flags[0]:return 0 if (flags[2] or flags[3]) else 1
    if flags[2] and flags[3]:return 2
    return -1


def evidence(model,views):
    if len(views)==0:return empty(),-1,0
    a=np.asarray(views,float)
    q=quality(model,a)
    row,n=pool(a,q)
    return row,tier(row[:,0]>0),n


def features(model,x):
    """Masked blocks with explicit availability and count normalization."""
    flag=(x[...,0]>0).astype(float)
    geom=np.clip((x[...,1:1+G]-model['geom'])/model['std'],-3,3)
    rgb=(x[...,1+G:]-model['center'])/model['scale'][:,None]
    block=np.concatenate([rgb,geom*(.20/np.sqrt(G))],axis=-1)
    block*=flag[...,None]/np.sqrt(np.maximum(1,flag.sum(-1)))[...,None,None]
    return np.concatenate([block.reshape((*x.shape[:-2],-1)),.13*flag],axis=-1)


def readout(model,row):
    return float(features(model,row) @ model['beta']+model['bias'])


def decide(model,views):
    row,t,n=evidence(model,views)
    flags=row[:,0]>0
    out=dict(status='regions',fieldValidated=False,used=n,regions=int(flags.sum()))
    if t<0:return out
    out['tier']=TIERS[t]
    if not model['allowed'][t]:return dict(out,status='calibration')
    score=readout(model,row)
    if not model['bounds'][0]<=score<=model['bounds'][1]:return dict(out,status='range')
    width=float(model['width'][t])
    out.update(status='supported',model='v27',low=round(max(0,score-width),1),
               high=round(min(100,score+width),1))
    if t==0:out['pct']=round(score,2)
    return out


def reference(views):
    x=np.concatenate(views)
    stats=[]
    for r in range(SHAPE[0]):
        a=x[x[:,r,0]>.085,r,1:]
        count=len(a)
        if not count:a=np.zeros((1,G+D))
        g,z=a[:,:G],a[:,G:]
        mu=z.mean(0)
        stats.append((g.mean(0),np.maximum(g.std(0),.045),mu,
                      max(.08,np.sqrt(((z-mu)**2).sum(1).mean())),count>=12))
    return {k:np.stack(v) for k,v in zip(('geom','std','center','scale','known'),zip(*stats))}


def fit(groups,y,lean=None,*,person_weights=None):
    """One weight per person, split over real views, true crops and masked examples."""
    if len(groups)!=len(y) or not np.isfinite(y).all() or len(y)<20:raise ValueError('Bad training cohort')
    model=reference([np.concatenate([a,b.reshape(-1,*SHAPE)]) for a,b in groups])
    xs=[];ids=[];weights=[]
    rng=np.random.default_rng(2701)
    for i,(full,crops) in enumerate(groups):
        cases=[]
        def add(x,w):
            if tier(x[:,0]>0)>=0:cases.append((x,w))
        combined=evidence(model,full)[0]
        add(combined,3.)
        for a in full:add(evidence(model,[a])[0],1/len(full))
        for a in crops[0]:add(evidence(model,[a])[0],1.)
        if len(full)>1:add(evidence(model,[crops[0,0],crops[1,1]])[0],1.)
        for j in range(3):
            x=combined.copy()
            if j==0:x[2:]=0
            elif j==1:x[:2]=0
            else:x[rng.random(len(x))<.35]=0
            add(x,.55)
        denom=sum(w for x,w in cases)
        for x,w in cases:
            xs.append(x);ids.append(i);weights.append(w/denom)
    if len(set(ids))<20:raise ValueError('Insufficient training support')
    x=features(model,np.stack(xs))
    weight=np.array(weights)
    if person_weights is not None:
        w=np.asarray(person_weights,float)
        if lean is not None or w.shape!=y.shape or not np.isfinite(w).all() or np.any(w<=0):
            raise ValueError('Invalid person weights')
        weight*=w[ids]
    elif lean is not None:weight*=np.where(lean[ids],4.,1.)
    center=np.average(x,axis=0,weights=weight)
    mean=np.average(y[ids],weights=weight)
    a=(x-center)*np.sqrt(weight[:,None])
    regularizer=(.018 if lean is None and person_weights is None else .004)*len(set(ids))
    dual=solve(a @ a.T+regularizer*np.eye(len(a)),(y[ids]-mean)*np.sqrt(weight),assume_a='pos')
    beta=a.T @ dual
    model.update(beta=beta,bias=mean-center @ beta,bounds=np.array([min(y),max(y)]))
    return model


def save(model,path=PATH):
    np.savez(path,schema='v27.1',field_validated=False,**model)


def load(path=PATH):
    with np.load(path,allow_pickle=False) as f:
        if f['schema']!='v27.1' or f['field_validated']:raise ValueError('Wrong model')
        sizes=dict(geom=(5,G),std=(5,G),center=(5,D),scale=(5,),known=(5,),beta=(5*(D+G+1),),
                   bias=(),bounds=(2,),allowed=(3,),width=(3,))
        model={k:f[k] for k in sizes}
    if any(v.shape!=sizes[k] or not np.isfinite(v).all() for k,v in model.items()):
        raise ValueError('Invalid model')
    if any(np.any(model[k]<=0) for k in ('std','scale','width')) or any(model[k].dtype!=bool for k in ('allowed','known')):
        raise ValueError('Invalid model scales')
    return model
