"""Post hoc diagnostic. Drop the last region before every supervised fit."""
import numpy as np
from itertools import combinations
import os
import study25 as study
from study25 import prior,old,s,v,m
from model24 import fit as ranked

PATH=m.PRIVATE/'five.npz'


def load():
    parent=m.prev.load()
    with np.load(PATH,allow_pickle=False) as data:
        if data['parent']!=m.fingerprint(parent) or bool(data['field_validated']):
            raise ValueError('Mismatched variant')
        head={k:data[k] for k in ('beta','bias')}
        cor={k:data[k] for k in ('center','scale','location','spread','coef')}
        stable=dict(beta=data['stable_beta'],bias=data['stable_bias'])
    if head['beta'].shape!=(5,1024) or stable['beta'].shape!=(5,1024) or cor['coef'].shape!=(5122,):
        raise ValueError('Invalid five-region fit')
    return (parent[0],head,cor),stable


def score(model,w,x):
    a=x[:5]
    return [m.prev.raw(model,a)[1],m.raw(model,w,a)]


def run(data,d,folds,original=None):
    legacy,bags,y,f,_,first,styles=data
    ok=np.array([len(b)>=2 for b in bags])
    ref=np.array([np.isfinite(a[0,:,0]).all(-1).sum()>=2 for a in legacy])
    n=len(y)
    inner=np.full((5,n),np.nan)
    for a,b in combinations(range(5),2):
        tr=ok&(folds!=a)&(folds!=b)
        vec=old.projection(d,tr)[:5]
        head=ranked([v.transform(bags[i][:,:5],vec) for i in np.flatnonzero(tr)],y[tr])
        for outer,held in ((a,b),(b,a)):
            for i in np.flatnonzero(ok&(folds==held)):
                inner[outer,i]=v.M.raw(head,v.transform(bags[i][:,:5],vec).mean(0))
    raw=np.full((n,2),np.nan)
    sd,drift,gap,early=[raw.copy() for _ in range(4)]
    passed=np.zeros_like(raw,bool)
    oof=np.full(n,np.nan)
    for k in range(6 if original is not None else 5):
        tr=ok&(folds!=k)
        vec=original[k,:6] if original is not None else old.projection(d,tr)
        rows=[v.transform(bags[i],vec) for i in np.flatnonzero(tr)]
        means=np.array([r.mean(0) for r in rows])
        base=v.M.fit(means,y[tr])
        yr=y[ref&(folds!=k)]
        base.update(bases=vec,bounds=[yr.min(),yr.max()])
        base['direction'],base['min_sim']=v.rule(means[:,0])
        reduced=[r[:,:5] for r in rows]
        head=ranked(reduced,y[tr])
        cor=m.prev.prior.fit(means[:,:5],inner[k,tr] if k<5 else oof[tr],y[tr],m.prev.prior.targets(y[tr],f[tr]))
        model=(base,head,cor)
        aug=v.transform(styles[tr,:5,:5].transpose(0,2,1,3),vec[:5])
        w=m.fit(model,reduced,aug)
        if k==5:
            np.savez(PATH,**head,**cor,stable_beta=w['beta'],stable_bias=w['bias'],
                     parent=m.fingerprint(m.prev.load()),field_validated=False)
            loaded=load()
            for x in means:
                np.testing.assert_allclose(score(*loaded,x),score(model,w,x))
            continue
        for i in np.flatnonzero(ok&(folds==k)):
            z=v.transform(bags[i],vec)
            x=z.mean(0)
            oof[i]=v.M.raw(head,x[:5])
            def pred(t):
                return np.array(score(model,w,t))
            raw[i]=pred(x)
            sd[i]=np.std([pred(t) for t in z],axis=0)
            drift[i]=abs(pred(z[0])-pred(v.transform(styles[i,:6,-1],vec)))
            if len(z)==4:
                gaps=np.array([abs(pred(z[a].mean(0))-pred(z[b].mean(0))) for a,b in study.PAIRS])
                gap[i]=gaps.mean(0)
                early[i]=gaps[0]
            if v.compare(base,bags[i])[0] is not None and yr.min()<=oof[i]<=yr.max():
                passed[i]=(yr.min()<=raw[i])&(raw[i]<=yr.max())&bool(yr.min()<=raw[i,0]<=yr.max())
    return raw,sd,drift,gap,early,passed


if __name__=='__main__':
    os.umask(0o077)
    data=s.load()
    original,_,_=s.verify_vectors(s.CACHE/'cpu.npz',*data[-2:])
    values=run(data,old.differences(*data[-2:]),np.arange(len(data[2]))%5,original)
    with np.load(m.PRIVATE/'oof.npz') as data24:
        combo=[np.column_stack([data24[k][:,:2],a]) for k,a in zip(('raw','sd','drift','gap','early','passed'),values)]
    study.NAMES=['v24','v25','five_ranked','five_stable']
    result=study.summarize(data,combo)
    for k,r in result['models'].items():
        print(k,r['accepted'],r['within'],r['gap'],r['all']['mae'],r['lean']['mae'])
    s.study.save(m.PRIVATE/'ablation.json',dict(models=result['models'],fixed=result['fixed'],four=result['four']))
