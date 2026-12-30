"""Fixed, order-invariant v17 set predictor with missing-band support."""
import json
from pathlib import Path
import numpy as np


def load():
    w=json.loads(Path(__file__).with_name('weights.json').read_text())
    if w['schema']!='v17-set-1' or w['field_validated'] is not False:
        raise ValueError('Invalid set model')
    return {k:np.asarray(v) if isinstance(v,list) else v for k,v in w.items()}


def inputs(x,w):
    ok=np.isfinite(x)
    z=np.where(ok,np.clip((x-w['center'])/w['scale'],-3,3),0.)
    a=np.concatenate([z,ok.astype(float)],axis=-1)
    if 'encoder' in w:
        h=np.tanh(a @ w['encoder']+w['offset'])
        a=np.concatenate([a,h],axis=-1)
    return a


def pool(x,key,center):
    # Use exactly the supported v15 bands. Discard single-frame outliers.
    x=np.array(x,float)
    active=np.zeros(6,bool)
    active[list(map(int,key))]=True
    target=np.zeros(6)
    target[active]=center
    x[:,~active]=np.nan
    x[abs(x-target)>.10]=np.nan
    return x[np.isfinite(x).any(axis=1)]


def predict(w,rows,pooled):
    if not pooled or pooled[2]<2:
        return None
    key,mid,_=pooled
    idx=list(map(int,key))
    if len(idx)<3 or not np.all((mid>=w['low'][idx])&(mid<=w['high'][idx])):
        return None
    a=pool(rows,key,mid)
    if len(a)<2 or (np.isfinite(a[:,idx]).sum(0)<2).any():
        return None
    z=inputs(a,w).mean(0)-w['avg']
    h=np.tanh(z @ w['W']+w['b'])
    mu,lv=z @ w['skip']+h @ w['V']+w['c']
    score=w['mean']+w['sd']*mu
    if not w['bounds'][0]<=score<=w['bounds'][1]:
        return None
    return float(score),float(w['sd']*np.exp(.5*np.clip(lv,-2,2)))
