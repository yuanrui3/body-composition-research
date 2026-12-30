"""Same-participant comparisons. Visibility is computed independently of all labels."""
import os,json,sys
import numpy as np
from itertools import combinations
from collections import Counter
import model26 as m
import study25 as previous
from study25 import s,v,old,report,PAIRS
from visibility import maps,assess,REGIONS

NAMES=['v24','v25','v26','no_dropout']
KEYS=('raw','sd','gap','early','passed')


def visibility(bags,outline=False):
    masks=[]
    counts=Counter()
    for i,bag in enumerate(bags):
        filename=m.PRIVATE/'maps'/f'{i}.npz'
        with np.load(filename) as a,np.load(m.ROOT/'rerun_v19/embeddings'/filename.name) as b:
            idx=b['ids'][np.isfinite(b['hi'][:,0]).all(1)&np.isfinite(b['lo'][:,0]).all(1)]
            np.testing.assert_array_equal(a['ids'],idx)
        info=[assess(r,outline) for r in maps(filename)]
        mask=np.stack([z[0] for z in info])
        assert mask.shape==bag.shape[:2] and (mask.sum(1)>=2).all()
        masks.append(mask)
        for _,reasons,_ in info:
            counts.update(reason for region in reasons for reason in region)
    a=np.vstack([z for z in masks if len(z)>=2])
    return masks,dict(frames=len(a),retained=dict(zip(REGIONS,a.sum(0).tolist())),
                      all_sampled_frames=len(np.vstack(masks)),flags=dict(counts))


def evaluate(data,masks,d,folds,original=None,variant="model",observer=None):
    legacy,bags,y,f,_,_,_=data
    n=len(y)
    ok=np.array([len(b)>=2 for b in bags])
    ref=np.array([np.isfinite(a[0,:,0]).all(-1).sum()>=2 for a in legacy])
    inner=np.full((5,n,2),np.nan)
    def projected(vec):
        return [v.transform(b,vec) for b in bags]
    def train_models(train,z):
        ix=np.flatnonzero(train)
        return [m.fit([z[i] for i in ix],[masks[i] for i in ix],y[ix],flag) for flag in (True,False)]
    for a,b in combinations(range(5),2):
        tr=ok&(folds!=a)&(folds!=b)
        z=projected(old.projection(d,tr))
        fits=train_models(tr,z)
        for outer,held in ((a,b),(b,a)):
            for i in np.flatnonzero(ok&(folds==held)):
                inner[outer,i]=[v.M.raw(h['head'],m.presentation(h,z[i],masks[i])) for h in fits]
    raw=np.full((n,2),np.nan)
    sd,gap,early,oof=[raw.copy() for _ in range(4)]
    passed=np.zeros_like(raw,bool)
    for k in range(6 if original is not None and observer is None else 5):
        tr=ok&(folds!=k)
        test=np.flatnonzero(ok&(folds==k))
        vec=original[k,:6] if original is not None else old.projection(d,tr)
        z=projected(vec)
        yr=y[ref&(folds!=k)]
        base=dict(bases=vec,bounds=[yr.min(),yr.max()])
        base['direction'],base['min_sim']=v.rule(np.stack([z[i][:,0].mean(0) for i in np.flatnonzero(tr)]))
        models=train_models(tr,z)
        for j,h in enumerate(models):
            x=np.stack([m.presentation(h,z[i],masks[i]) for i in np.flatnonzero(tr)])
            if k<5:assert np.isnan(inner[k,test]).all()
            p=inner[k,tr,j] if k<5 else oof[tr,j]
            h['cor']=m.m.prior.fit(x,p,y[tr],np.where(f[tr]&(y[tr]<20),4.,1.))
        if k==5:
            parent=m.m.load()
            np.testing.assert_allclose(vec,parent[0]['bases'])
            path=m.PRIVATE/(variant+".npz")
            m.save(parent,models[0],path)
            _,loaded=m.load(path)
            for i in np.flatnonzero(ok):
                np.testing.assert_allclose(m.raw(loaded,z[i],masks[i]),m.raw(models[0],z[i],masks[i]))
            break
        for i in test:
            if observer is not None:
                observer(i,base,models[0],z[i])
            def score(idx):
                return np.array([m.raw(h,z[i][idx],masks[i][idx]) for h in models])
            oof[i],raw[i]=score(slice(None)).T
            sd[i]=np.std([score([j])[:,1] for j in range(len(z[i]))],axis=0)
            if len(z[i])==4:
                diffs=[abs(score(a)[:,1]-score(b)[:,1]) for a,b in PAIRS]
                gap[i]=np.mean(diffs,0)
                early[i]=diffs[0]
            for j,h in enumerate(models):
                decision=m.decision((base,),h,bags[i],masks[i])
                passed[i,j]=decision['v26'] is not None
                if passed[i,j]:np.testing.assert_allclose(raw[i,j],decision['v26'])
    return raw,sd,gap,early,passed


def summarize(data,values):
    y,f=data[2:4]
    raw,sd,gap,early,passed=values
    fixed=passed[:,0]&passed[:,1]
    common=fixed&passed[:,2]
    ok=np.isfinite(raw).all(1)
    four=fixed&np.isfinite(gap).all(1)
    assert ok.sum()==100
    result={}
    for j,name in enumerate(NAMES):
        row=dict(accepted=int(passed[:,j].sum()),lost=int((fixed&~passed[:,j]).sum()),
                 within=sd[fixed,j].mean(),between=raw[fixed,j].std(),
                 gap=gap[four,j].mean(),early=early[four,j].mean(),
                 complete_mae=abs(raw[ok,j]-y[ok]).mean(),common_mae=abs(raw[common,j]-y[common]).mean())
        for key,g in [('all',fixed),('women',fixed&f),('lean',fixed&f&(y<20)),('other',fixed&f&(y>=20)),('men',fixed&~f)]:
            row[key]=old.metrics(raw[g,j],y[g])
        result[name]=row
    a,b=result['v24'],result['v26']
    checks=dict(coverage=b['lost']==0,sd=b['within']<a['within'],gap=b['gap']<a['gap'],
                spread=b['between']>=.95*a['between'],lean=b['lean']['mae']<=a['lean']['mae'],
                overall=b['all']['mae']<=a['all']['mae']+.10,other=b['other']['mae']<=a['other']['mae']+.10)
    delta={}
    for j,key in enumerate(NAMES[:2]):
        lean=fixed&f&(y<20)
        delta[key]=dict(lean=report(abs(raw[lean,2]-y[lean]),abs(raw[lean,j]-y[lean])),
                        gap=report(gap[four,2],gap[four,j]),within=report(sd[fixed,2],sd[fixed,j]),
                        overall=report(abs(raw[fixed,2]-y[fixed]),abs(raw[fixed,j]-y[fixed])))
    return dict(offered=len(y),fixed=int(fixed.sum()),common=int(common.sum()),four=int(four.sum()),
                models=result,checks={k:bool(x) for k,x in checks.items()},vs=delta)


def main(outline=False):
    os.umask(0o077)
    data=s.load()
    masks,flags=visibility(data[1],outline)
    tag="outline_" if outline else ""
    d=old.differences(*data[-2:])
    original,_,_=s.verify_vectors(s.CACHE/'cpu.npz',*data[-2:])
    n=len(data[2])
    def run(folds,vec=None):
        if vec is not None:
            with np.load(m.ROOT/'rerun_v25/oof.npz') as cache:
                base=[cache[k][:,:2] for k in KEYS]
        else:
            raw,sd,_,gap,early,passed=previous.evaluate(data,d,folds)
            base=[a[:,:2] for a in (raw,sd,gap,early,passed)]
        a=evaluate(data,masks,d,folds,vec,tag+"model")
        values=[np.column_stack([u,v]) for u,v in zip(base,a)]
        if vec is not None:np.savez(m.PRIVATE/(tag+'oof.npz'),**dict(zip(KEYS,values)))
        return summarize(data,values)
    result=run(np.arange(n)%5,original)
    result['visibility']=flags
    s.study.save(m.PRIVATE/(tag+'primary.json'),result)
    print(result['checks'],flags,flush=True)
    for k,r in result['models'].items():
        print(k,r['within'],r['gap'],r['all']['mae'],r['lean']['mae'],r['other']['mae'],flush=True)
    repeats=[]
    for seed in range(2200,2210):
        repeats.append(run(np.random.default_rng(seed).permutation(n)%5))
        print(seed,flush=True)
    cols=['within','between','gap','early','lost','all','women','lean','other']
    def vec(r):
        return [r[k]['mae'] if isinstance(r[k],dict) else r[k] for k in cols]
    a=np.array([[vec(r['models'][name]) for name in NAMES] for r in repeats])
    result['repeats']=dict(columns=cols,names=NAMES,means=a.mean(0),lower_vs_v24=(a[:,2]<a[:,0]).sum(0),
            lower_vs_v25=(a[:,2]<a[:,1]).sum(0),count=len(repeats),
            passed={k:sum(r['checks'][k] for r in repeats) for k in result['checks']})
    s.study.save(m.PRIVATE/(tag+'results.json'),result)

if __name__=='__main__':main('--outline' in sys.argv)
