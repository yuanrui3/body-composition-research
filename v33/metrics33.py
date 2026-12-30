"""Paired effects, sign flips and Holm correction for absolute errors."""
import itertools
import numpy as np

def effect(d):
    rng=np.random.default_rng(3303)
    means=rng.choice(d,(10000,len(d))).mean(1)
    return [float(d.mean()),*np.quantile(means,[.025,.975]).tolist()]

def pvalue(d):
    tol=abs(d.sum())-1e-10
    if len(d)<=16:
        signs=np.array(list(itertools.product([-1,1],repeat=len(d))))
        return float((np.abs(signs @ d)>=tol).mean())
    rng=np.random.default_rng(3304)
    ge=sum((np.abs((rng.integers(2,size=(1000,len(d)))*2-1)@d)>=tol).sum() for _ in range(100))
    return (int(ge)+1)/100001

def holm(values):
    order=np.argsort(values)
    corrected=np.zeros(len(order))
    corrected[order]=np.minimum(1,np.maximum.accumulate(np.array(values)[order]*np.arange(len(order),0,-1)))
    return corrected

def summarize(y,p):
    assert len(y)>=5
    r=dict(n=len(y))
    for k,v in p.items():
        e=v-y
        assert np.isfinite(e).all()
        r[k]=dict(mae=abs(e).mean(),bias=e.mean(),under5=int((abs(e)<5).sum()),over=int((e>0).sum()),
                  median=np.median(abs(e)),rmse=np.sqrt(np.mean(e**2)))
    return r
