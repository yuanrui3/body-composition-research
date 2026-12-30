"""Research only. Inputs are visual, inference never uses subgroup or reference."""
import numpy as np

TRAITS=('arm','leg','veins','taper','midsection','thigh')
ALL=tuple(range(6))

def validate(x):
    x=np.asarray(x,float)
    if x.ndim!=2 or x.shape[1]!=6 or not (np.isnan(x)|np.isin(x,[0,1,2,3])).all():
        raise ValueError('Expected six ordinal ratings or NaN')
    return x

def design(local,direct,x,cols,use_direct,mu):
    parts=[local[:,None]]
    if use_direct:parts.append(direct[:,None])
    r=x[:,cols]
    return np.column_stack([*parts,np.where(np.isnan(r),mu,r),np.isnan(r)])

def fit(local,direct,x,y,lean,*,cols=ALL,alpha=.5,weight=3.,use_direct=True,constant=False):
    x=validate(x)
    cols=np.asarray(cols,dtype=int)
    if len(x)<20 or not np.isfinite(np.stack([local,direct,y])).all() or alpha<=0 or weight<=0:
        raise ValueError('Invalid training input')
    mu=np.nansum(x[:,cols],0)/np.maximum(1,np.isfinite(x[:,cols]).sum(0))
    z=design(local,direct,x,cols,use_direct,mu)
    center=z.mean(0)
    scale=np.maximum(.5,z.std(0))
    z=np.c_[np.ones(len(x)),(z-center)/scale]
    if constant:z[:,1:]=0.
    w=np.where(lean,weight,1.)
    share=.30 if use_direct else 0.
    target=y-local-share*(direct-local)
    beta=np.linalg.solve((z.T*w)@z+alpha*w.sum()*np.eye(z.shape[1]),(z.T*w)@target)
    return dict(cols=cols,mu=mu,center=center,scale=scale,beta=beta,share=share)

def predict(h,local,direct,x):
    x=validate(x)
    local,direct=np.asarray(local,float),np.asarray(direct,float)
    if local.shape!=direct.shape or local.shape!=(len(x),):
        raise ValueError('Misaligned input')
    ok=np.isfinite(local)
    if h['share']>0:ok&=np.isfinite(direct)&(direct>0)&(direct<100)
    if len(h['cols']):ok&=np.isfinite(x[:,h['cols']]).any(1)
    p=np.where(np.isfinite(local),local,np.nan)
    z=design(local[ok],direct[ok],x[ok],h['cols'],h['share']>0,h['mu'])
    delta=h['beta'][0]+((z-h['center'])/h['scale'])@h['beta'][1:]
    origin=local[ok] if not h['share'] else local[ok]+h['share']*(direct[ok]-local[ok])
    p[ok]=np.clip(origin+np.clip(delta,-4.,4.),0.,100.)
    return p

def load(path,budget,*,ratings_only=False):
    """Load the main estimator or the pre-specified control without a Gemini percentage."""
    with np.load(path,allow_pickle=False) as z:
        prefix=('ratings' if ratings_only else 'b')+f'{budget}_'
        if budget not in (1,4) or z['schema']!='v33.research.1' or z['field_validated']:
            raise ValueError('Unknown budget or bundle')
        h={k[len(prefix):]:z[k] for k in z if k.startswith(prefix)}
    if (set(h)!={'cols','mu','center','scale','beta','share'} or
        not all(np.isfinite(a).all() for a in h.values()) or np.any(h['scale']<=0)
        or not np.array_equal(h['cols'],ALL) or h['share']!=(0 if ratings_only else .30)
        or h['beta'].shape!=((14,) if ratings_only else (15,)) or h['mu'].shape!=(6,)
        or h['center'].shape!=h['scale'].shape or h['center'].shape!=(len(h['beta'])-1,)):
        raise ValueError('Invalid calibration')
    h["budget"]=budget
    return h
