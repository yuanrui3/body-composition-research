"""Test held-out frame variation and agreement of disjoint two-frame estimates."""
import os
import numpy as np
from itertools import combinations
import model25 as m
import study24 as prior
from study24 import old,s,v,report

NAMES=['v24','v25','real_only','v23']
PAIRS=[([0,1],[2,3]),([0,2],[1,3]),([0,3],[1,2])]


def evaluate(data,d,folds,original=None):
    legacy,bags,y,f,_,first,styles=data
    n=len(y)
    ok=np.array([len(b)>=2 for b in bags])
    ref=np.array([np.isfinite(a[0,:,0]).all(-1).sum()>=2 for a in legacy])
    inner=np.full((5,n),np.nan)
    for a,b in combinations(range(5),2):
        train=ok&(folds!=a)&(folds!=b)
        vec=old.projection(d,train)
        _,_,_,head=prior.bases(bags,train,vec,y)
        for outer,held in ((a,b),(b,a)):
            for i in np.flatnonzero(ok&(folds==held)):
                inner[outer,i]=v.M.raw(head,v.transform(bags[i],vec).mean(0))
    raw=np.full((n,4),np.nan)
    sd,drift,gap,early=[raw.copy() for _ in range(4)]
    passed=np.zeros_like(raw,bool)
    for k in range(5):
        train=ok&(folds!=k)
        test=np.flatnonzero(ok&(folds==k))
        vec=original[k,:6] if original is not None else old.projection(d,train)
        rows,x,base,head=prior.bases(bags,train,vec,y)
        yr=y[ref&(folds!=k)]
        base.update(bases=vec,bounds=[yr.min(),yr.max()])
        base['direction'],base['min_sim']=v.rule(x[:,0])
        assert np.isnan(inner[k,test]).all()
        cor=m.prev.prior.fit(x,inner[k,train],y[train],m.prev.prior.targets(y[train],f[train]))
        model=(base,head,cor)
        aug=v.transform(styles[train,:6,:5].transpose(0,2,1,3),vec)
        w=m.fit(model,rows,aug)
        control=m.fit(model,rows)
        concat=v.transform(np.vstack([np.vstack([bags[i],styles[i,:6,-1][None]]) for i in test]),vec)
        q=prior.v23_scores(rows,y[train],concat)
        start=0
        for i in test:
            end=start+len(bags[i])+1
            z=concat[start:end]
            p=q[start:end]
            start=end
            def score(idx):
                a=z[idx].mean(0)
                r,t=m.prev.raw(model,a)
                return np.array([t,t+v.M.raw(w,a),t+v.M.raw(control,a),p[idx].mean()])
            raw[i]=score(slice(None,-1))
            frames=np.stack([score([j]) for j in range(len(z))])
            sd[i]=frames[:-1].std(0)
            drift[i]=abs(frames[0]-frames[-1])
            if len(z)==5:
                delta=np.array([abs(score(a)-score(b)) for a,b in PAIRS])
                early[i]=delta[0]
                gap[i]=delta.mean(0)
            if m.prev.decision(model,bags[i])['v24'] is not None:
                passed[i]=(raw[i]>=yr.min())&(raw[i]<=yr.max())
            out=m.decision(model,w,bags[i])
            assert (out['v25'] is not None)==passed[i,1]
            if out['v25'] is not None:
                np.testing.assert_allclose(raw[i,1],out['v25'])
    if original is not None:
        with np.load(m.ROOT/'rerun_v24/oof.npz') as data24:
            for name,arr in [('raw',raw),('sd',sd),('drift',drift),('passed',passed)]:
                np.testing.assert_allclose(arr[:,[0,3]],data24[name][:,[3,4]],atol=1e-6)
        full=m.prev.load()
        vec=full[0]['bases']
        w=m.fit(full,[v.transform(bags[i],vec) for i in np.flatnonzero(ok)],
                v.transform(styles[ok,:6,:5].transpose(0,2,1,3),vec))
        m.save(full,w)
        loaded=m.load()
        np.testing.assert_array_equal(loaded[1]['beta'],w['beta'])
        np.savez(m.PRIVATE/'oof.npz',raw=raw,sd=sd,gap=gap,early=early,drift=drift,passed=passed)
    return raw,sd,drift,gap,early,passed


def summarize(data,arrays):
    raw,sd,drift,gap,early,passed=arrays
    y,f=data[2:4]
    fixed=passed[:,0]
    complete=np.isfinite(raw[:,0])
    four=fixed&np.isfinite(gap[:,0])
    result={}
    for j,k in enumerate(NAMES):
        p=raw[:,j]
        row=dict(accepted=int(passed[:,j].sum()),lost=int((fixed&~passed[:,j]).sum()),
                 complete_mae=abs(p[complete]-y[complete]).mean(),
                 within=sd[fixed,j].mean(),between=p[fixed].std(),drift=drift[complete,j].mean(),
                 gap=gap[four,j].mean(),gap_p90=np.quantile(gap[four,j],.90),early=early[four,j].mean())
        for label,mask in [('all',fixed),('women',fixed&f),('lean',fixed&f&(y<20)),
                           ('other',fixed&f&(y>=20)),('men',fixed&~f)]:
            row[label]=old.metrics(p[mask],y[mask])
        result[k]=row
    checks={k:result['v25'][k]['mae']-result['v24'][k]['mae']<=.10 for k in ['all','women','lean','other']}
    checks.update({k:result['v25'][k]<=.85*result['v24'][k] for k in ('within','gap')})
    checks.update(spread=result['v25']['between']>=.95*result['v24']['between'],coverage=result['v25']['lost']==0)
    return dict(offered=len(y),complete=int(complete.sum()),fixed=int(fixed.sum()),four=int(four.sum()),
                models=result,checks={k:bool(x) for k,x in checks.items()},
                paired=dict(frame_sd=report(sd[fixed,1],sd[fixed,0]),gap=report(gap[four,1],gap[four,0]),
                            mae=report(abs(raw[fixed,1]-y[fixed]),abs(raw[fixed,0]-y[fixed]))))


def main():
    os.umask(0o077)
    m.PRIVATE.mkdir(exist_ok=True,mode=0o700)
    data=s.load()
    d=old.differences(*data[-2:])
    original,_,_=s.verify_vectors(s.CACHE/'cpu.npz',*data[-2:])
    n=len(data[2])
    result=summarize(data,evaluate(data,d,np.arange(n)%5,original))
    s.study.save(m.PRIVATE/'primary.json',result)
    print(result['checks'],flush=True)
    res=[]
    for seed in range(2200,2210):
        res.append(summarize(data,evaluate(data,d,np.random.default_rng(seed).permutation(n)%5)))
        print(seed,flush=True)
    cols=['within','between','drift','gap','early','lost','all','women','lean','other']
    def vec(z):
        return [z[k]['mae'] if isinstance(z[k],dict) else z[k] for k in cols]
    a=np.array([[vec(r['models'][k]) for k in NAMES] for r in res])
    result['repeated']=dict(count=len(res),names=NAMES,columns=cols,average=a.mean(0),
                            lower_than_v24=(a[:,1]<a[:,0]).sum(0),
                            checks={k:sum(r['checks'][k] for r in res) for k in result['checks']})
    s.study.save(m.PRIVATE/'results.json',result)


if __name__=='__main__':
    main()
