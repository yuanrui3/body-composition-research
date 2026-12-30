"""Masked six-region model. No demographic or prior-session inputs at inference."""
from pathlib import Path
import sys,numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/n) for n in ('v25','v24','v22','v21','v20')]
import model25 as prev
m=prev.prev
v=m.base
PRIVATE=ROOT/'rerun_v26'


def encode(center,scale,z,keep):
    """Pool only accepted observations of each region. Missing blocks contribute zero."""
    keep=np.asarray(keep)
    if (keep.dtype!=bool or z.ndim!=3 or z.shape[1:]!=center.shape or keep.shape!=z.shape[:2]
            or not np.isfinite(z[keep]).all()):
        raise ValueError('Invalid region evidence')
    count=keep.sum(0)
    mask=count>0
    if not mask.any():raise ValueError('No regions')
    mu=np.where(keep[:,:,None],z,0.).sum(0)/np.maximum(count[:,None],1)
    return (np.where(mask[:,None],(mu-center)/scale[:,None],0.)*np.sqrt(len(mask)/mask.sum())).reshape(1,-1)


def fit(rows,masks,y,dropout=True):
    if len(rows)!=len(y) or len(masks)!=len(y):raise ValueError('Mismatched people')
    means=np.array([b.mean(0) for b in rows])
    center=means.mean(0)
    scale=np.maximum(np.sqrt(((means-center)**2).sum(2).mean(0)),1e-8)
    rng=np.random.default_rng(2601)
    bags=[]
    for b,mask in zip(rows,masks):
        pooled=encode(center,scale,b,mask)
        examples=[encode(center,scale,b[j:j+1],mask[j:j+1]) for j in range(len(b)) if mask[j].any()]
        if dropout:
            for _ in range(2):
                use=mask.copy()
                avail=np.flatnonzero(use.any(0))
                n=min(max(0,len(avail)-2),int(rng.integers(1,4)))
                use[:,rng.choice(avail,n,replace=False)]=False
                examples.append(encode(center,scale,b,use))
        # Preserve the person target exactly. Rows are symmetric deviations
        # about the pooled estimate. The mean is independent of dropout count.
        dev=np.stack(examples)-pooled
        bags.append(pooled+np.concatenate((dev,-dev)))
    head=m.fit(bags,y,.55)
    return dict(center=center,scale=scale,head=head)


def presentation(model,z,keep):
    return encode(model['center'],model['scale'],z,keep)


def raw(model,z,keep):
    x=presentation(model,z,keep)
    return m.prior.raw_pair(model['head'],model['cor'],x)


def decision(parent,model,views,masks):
    a=np.asarray(views,float)
    keep=np.asarray(masks)
    out=dict(v26=None,status='need_views',field_validated=False)
    if len(a)<2:return out
    if a.ndim!=3 or a.shape[1:]!=parent[0]['bases'].shape[::2] or keep.dtype!=bool or keep.shape!=a.shape[:2]:
        return dict(out,status='regions')
    if not np.isfinite(a[:,0]).all() or not np.isfinite(a[keep]).all():
        return dict(out,status='regions')
    if len({z.tobytes() for z in a})!=len(a):return dict(out,status='duplicate')
    valid=np.flatnonzero(keep.sum(1)>=2)
    if len(valid)<2:return dict(out,status='occlusion')
    idx=valid[np.linspace(0,len(valid)-1,min(4,len(valid))).round().astype(int)]
    x=v.transform(np.where(np.isfinite(a[idx]),a[idx],0),parent[0]['bases'])
    if not v.support(parent[0],x[:,0].mean(0)):return dict(out,status='appearance')
    p,q=raw(model,x,keep[idx])
    lo,hi=parent[0]['bounds']
    if not lo<=p<=hi or not lo<=q<=hi:return dict(out,status='range')
    return dict(out,v26=q,status='supported',used=len(idx))


def save(parent,model,path=PRIVATE/'model.npz'):
    np.savez(path,schema='v26-1',field_validated=False,parent=prev.fingerprint(parent),
             location26=model['center'],scale26=model['scale'],**model['head'],**model['cor'])


def load(path=PRIVATE/'model.npz'):
    parent=m.load()
    with np.load(path,allow_pickle=False) as d:
        if d['schema']!='v26-1' or d['field_validated'] or d['parent']!=prev.fingerprint(parent):
            raise ValueError('Incompatible model')
        shapes=dict(location26=(6,1024),scale26=(6,),beta=(1,6144),bias=(),coef=(6146,),
                    location=(),spread=(),center=(1,6144),scale=(1,))
        a={k:d[k] for k in shapes}
        if any(t.shape!=shapes[k] or not np.isfinite(t).all() for k,t in a.items()) or any(np.any(a[k]<=0) for k in ('scale','spread','scale26')):
            raise ValueError('Invalid weights')
    return parent,dict(center=a.pop('location26'),scale=a.pop('scale26'),
                       head=dict(beta=a.pop('beta'),bias=a.pop('bias')),cor=a)
