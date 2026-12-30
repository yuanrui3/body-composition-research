"""Nested participant-disjoint study of the v24 tradeoff."""
import os,json
import numpy as np
import model24 as m
import study22 as old
import model23 as ridge
from itertools import combinations

s=old.s
v=m.base
report=s.study.study19.study18.report
NAMES=['v21','v22','penalty_only','v24','v23']


def bases(bags,chosen,projection,y):
    rows=[v.transform(bags[i],projection) for i in np.flatnonzero(chosen)]
    means=np.stack([z.mean(0) for z in rows])
    return rows,means,v.M.fit(means,y[chosen]),m.fit(rows,y[chosen])


def v23_scores(rows,y,frames):
    x=np.vstack(rows)
    ids=np.repeat(np.arange(len(rows)),[len(r) for r in rows])
    a,b=[ridge.prep(x,ids,key) for key in ('full','angles')]
    fit=ridge.Fit(ridge.encode(a,x),ids,y,1)
    dual,gamma=fit.solve(ridge.encode(b,x))
    return fit.intercept+ridge.encode(a,frames) @ (fit.x.T @ dual)+ridge.encode(b,frames) @ gamma


def evaluate(data,d,folds,original=None):
    legacy,bags,y,f,_,first,styles=data
    ok=np.array([len(b)>=2 for b in bags])
    ref=np.array([np.isfinite(a[0,:,0]).all(-1).sum()>=2 for a in legacy])
    n=len(y)
    inner=np.full((5,n,2),np.nan)
    for a,b in combinations(range(5),2):
        train=ok&(folds!=a)&(folds!=b)
        vec=old.projection(d,train)
        _,_,parent,head=bases(bags,train,vec,y)
        for outer,held in ((a,b),(b,a)):
            for i in np.flatnonzero(ok&(folds==held)):
                x=v.transform(bags[i],vec).mean(0)
                inner[outer,i]=[v.M.raw(t,x) for t in (parent,head)]
    raw=np.full((n,5),np.nan)
    sd=raw.copy()
    drift=raw.copy()
    passed=np.zeros((n,5),bool)
    for k in range(5):
        train=ok&(folds!=k)
        test=np.flatnonzero(ok&(folds==k))
        assert np.isnan(inner[k,test]).all()
        vec=original[k,:6] if original is not None else old.projection(d,train)
        rows,x,parent,head=bases(bags,train,vec,y)
        yr=y[ref&(folds!=k)]
        parent.update(bases=vec,bounds=[yr.min(),yr.max()])
        parent['direction'],parent['min_sim']=v.rule(x[:,0])
        w,cor=[m.prior.fit(x,inner[k,train,j],y[train],m.prior.targets(y[train],f[train])) for j in (0,1)]
        model=(parent,head,cor)
        concat=v.transform(np.vstack([np.vstack([bags[i],styles[i,:6,-1][None]]) for i in test]),vec)
        pred23=v23_scores(rows,y[train],concat)
        start=0
        def score(z):
            return [*m.prior.raw_pair(parent,w,z),*m.raw(model,z)]
        for i in test:
            end=start+len(bags[i])+1
            z=concat[start:end]
            q=pred23[start:end]
            start=end
            mean=z[:-1].mean(0)
            raw[i]=[*score(mean),q[:-1].mean()]
            per_frame=np.column_stack(([score(t) for t in z],q))
            sd[i]=per_frame[:-1].std(0)
            drift[i]=abs(per_frame[0]-per_frame[-1])
            if v.support(parent,mean[0]):
                within=(raw[i]>=yr.min())&(raw[i]<=yr.max())
                passed[i]=within&within[0]
                passed[i,3]&=within[2]
            if original is not None:
                val=m.decision(model,bags[i])['v24']
                assert (val is not None)==passed[i,3]
                if val is not None: np.testing.assert_allclose(val,raw[i,3],atol=1e-7)
    if original is not None:
        with np.load(m.ROOT/'rerun_v22/oof.npz') as prev:
            np.testing.assert_allclose(raw[:,:2],prev['raw'][:,:2],atol=1e-6)
            np.testing.assert_array_equal(passed[:,:2],np.isfinite(prev['scores'][:,:2]))
        with np.load(m.ROOT/'rerun_v23/oof.npz') as prev:
            np.testing.assert_allclose(raw[:,4],prev['full_angles_consistent'],atol=1e-6)
        parent=v.load(m.ROOT/'rerun_v21/cpu/full.npz')
        _,x,_,head=bases(bags,ok,parent['bases'],y)
        cor=m.prior.fit(x,raw[ok,2],y[ok],m.prior.targets(y[ok],f[ok]))
        m.save((parent,head,cor))
        loaded=m.load()
        for row in x:
            np.testing.assert_allclose(m.raw(loaded,row),m.raw((parent,head,cor),row))
        np.savez(m.PRIVATE/'oof.npz',raw=raw,passed=passed,sd=sd,drift=drift)
    return raw,passed,sd,drift


def summary(data,values):
    _,_,y,f,*_=data
    raw,passed,sd,drift=values
    fixed=passed[:,0]
    ok=np.isfinite(raw).all(1)
    result={}
    for j,key in enumerate(NAMES):
        p=raw[:,j]
        row=dict(accepted=int(passed[:,j].sum()),lost=int((fixed&~passed[:,j]).sum()),
                 all_complete=old.metrics(p[ok],y[ok]),within_sd=sd[fixed,j].mean(),
                 between_sd=p[fixed].std(),lighting_drift=drift[ok,j].mean())
        for name,group in old.groups(y,f,raw[:,0]).items():
            valid=fixed&group
            if valid.any():
                row[name]=old.metrics(p[valid],y[valid])
                if j==3:
                    for u in (0,1):
                        row[name]['vs_'+NAMES[u]]=report(abs(p[valid]-y[valid]),abs(raw[valid,u]-y[valid]))
        result[key]=row
    r,t=result['v22'],result['v24']
    checks=dict(coverage=t['lost']==0,stability=t['within_sd']<=.90*r['within_sd'],
                spread=t['between_sd']>=.95*r['between_sd'])
    for k in ('all','lean_women','other_women'):
        checks[k]=t[k]['mae']<=r[k]['mae']+.10
    checks['other_women_vs_v21']=t['other_women']['mae']<=result['v21']['other_women']['mae']
    return dict(offered=len(y),complete=int(ok.sum()),fixed=int(fixed.sum()),models=result,
                checks={k:bool(z) for k,z in checks.items()})


def main():
    os.umask(0o077)
    m.PRIVATE.mkdir(exist_ok=True,mode=0o700)
    data=s.load()
    d=old.differences(*data[-2:])
    original,_,_=s.verify_vectors(s.CACHE/'cpu.npz',*data[-2:])
    n=len(data[2])
    result=summary(data,evaluate(data,d,np.arange(n)%5,original))
    for k,r in result['models'].items():
        print(k,*(round(r[g]['mae'],3) for g in ('all','lean_women','other_women')),
              r['within_sd'],r['between_sd'],r['lighting_drift'],r['lost'],flush=True)
    print(result['checks'],flush=True)
    s.study.save(m.PRIVATE/'primary.json',result)
    other=[]
    for seed in range(2200,2210):
        other.append(summary(data,evaluate(data,d,np.random.default_rng(seed).permutation(n)%5)))
        print('Completed',seed,flush=True)
    def extract(r):
        return [r[k]['mae'] for k in ('all','women','lean_women','other_women','men')]+[r[k] for k in ('within_sd','between_sd','lighting_drift','lost')]
    a=np.array([[extract(g['models'][k]) for k in NAMES] for g in other])
    result['repeated']=dict(splits=len(other),names=NAMES,columns=['mae_all','mae_women','mae_lean','mae_other_women','mae_men','within_sd','between_sd','lighting_drift','lost'],
                            average=a.mean(0),lower_than_v22=(a[:,3]<a[:,1]).sum(0),
                            check_counts={k:sum(r['checks'][k] for r in other) for k in result['checks']})
    s.study.save(m.PRIVATE/'results.json',result)


if __name__=='__main__':
    main()
