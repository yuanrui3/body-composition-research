"""Region-wise linear model with optional pairwise logistic supervision."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

BAND_WIDTH = 5
VOTES = ('low','right','high')


def mean_views(views):
    a = np.asarray(views)
    if a.ndim != 3 or not len(a) or not np.isfinite(a).all():
        raise ValueError('Expected complete original views')
    return a.mean(0)


def pairs(y):
    i,j = np.triu_indices(len(y),1)
    delta = y[i]-y[j]
    keep = np.abs(delta)>=2
    return i[keep],j[keep],np.sign(delta[keep])


def objective(t, design, target, pair):
    pred = design @ t
    residual = pred-target
    n = len(target)
    val = .5*residual @ residual/n + .002*(t @ t)
    g = residual/n
    if pair is not None and len(pair[0]):
        i,j,sign = pair
        margin = 2*sign*(pred[i]-pred[j])
        val += .5*np.logaddexp(0,-margin).mean()
        coeff = -sign*expit(-margin)/len(i)
        g = g + np.bincount(i,coeff,minlength=n)-np.bincount(j,coeff,minlength=n)
    return val, design.T @ g+.004*t


def fit(x,y,rank=True):
    x,y = np.asarray(x,float),np.asarray(y,float)
    n,r,d = x.shape
    if y.shape!=(n,) or not np.isfinite(x).all() or not np.isfinite(y).all() or y.std()<1e-8:
        raise ValueError('Invalid training data')
    center = x.mean(0)
    scale = np.sqrt(np.mean(np.sum((x-center)**2,axis=2),axis=0)*r)
    z = ((x-center)/np.maximum(scale[None,:,None],1e-8)).reshape(n,-1)
    # Work in the exact row space so optimization dimension is at most n-1.
    val,u = np.linalg.eigh(z @ z.T)
    keep = val>1e-10
    u,s = u[:,keep],np.sqrt(val[keep])
    if not len(s):
        raise ValueError('No training variation')
    target = (y-y.mean())/y.std()
    opt = minimize(objective,np.zeros(len(s)),args=(u*s,target,pairs(y) if rank else None),
                   method='L-BFGS-B',jac=True,options={'ftol':1e-12,'maxiter':300})
    if not opt.success:
        raise RuntimeError(opt.message)
    beta = ((u @ (opt.x/s)) @ z).reshape(r,d)*y.std()/np.maximum(scale[:,None],1e-8)
    return dict(schema='v20-regional-1',field_validated=False,rank=rank,
                beta=beta,bias=float(y.mean()-(center*beta).sum()),bounds=[float(y.min()),float(y.max())])


def raw(w,x):
    a = np.asarray(x)
    if a.shape != w['beta'].shape or not np.isfinite(a).all():
        raise ValueError('Missing or invalid region')
    return float((a*w['beta']).sum()+w['bias'])


def compare(w,views):
    if len(views)<2:
        return None,'need_views'
    a = np.asarray(views)
    if a.ndim!=3 or a.shape[1:]!=w['beta'].shape or not np.isfinite(a).all():
        return None,'regions'
    selected = a[np.linspace(0,len(a)-1,min(4,len(a))).round().astype(int)]
    x = mean_views(selected)
    if x[0] @ w['direction']<w['min_sim']:
        return None,'appearance'
    val = raw(w,x)
    if not w['bounds'][0]<=val<=w['bounds'][1]:
        return None,'range'
    return val,'supported'


def load(path=Path(__file__).resolve().parents[1]/'rerun_v20/weights.json'):
    w = json.loads(path.read_text())
    if w['schema']!='v20-regional-1' or w['field_validated'] is not False or not w['rank']:
        raise ValueError('Invalid model')
    for k in ('beta','direction'):
        w[k] = np.asarray(w[k])
    if w['beta'].shape!=(6,1024) or w['direction'].shape!=(1024,):
        raise ValueError('Invalid dimensions')
    return w


def band(val):
    low = int(val//BAND_WIDTH)*BAND_WIDTH
    return f'{low}-{low+BAND_WIDTH}'


def adjust(val,counts):
    nums = [counts.get(band(val)+'/'+k,0) for k in VOTES]
    if not all(type(n) is int and n>=0 for n in nums):
        raise ValueError('Expected nonnegative counts')
    low,_,high = nums
    n = sum(nums)
    return val if n<5 else val+2*(low-high)/(8+n)
