"""Apply the original v26 Outline held-out fits to 960 x 540 features."""
import os,numpy as np
from study27 import ROOT,CACHE,prev,metrics,save
from collections import Counter


def paired_summary(before,after):
    """Descriptive adult-level bootstrap. The two predictions stay paired in every draw."""
    change=np.asarray(after)-np.asarray(before)
    if change.ndim!=1 or not np.isfinite(change).all() or len(change)<10:
        raise ValueError('Expected at least ten finite paired observations')
    rng=np.random.default_rng(2702)
    means=rng.choice(change,size=(10000,len(change))).mean(axis=1)
    lo,hi=np.quantile(means,[.025,.975])
    return dict(n=len(change),change=change.mean(),low=lo,high=hi)


def run():
    os.umask(0o077)
    data=prev.s.load()
    y,f=data[2:4]
    masks,_=prev.visibility(data[1],True)
    vec,_,_=prev.s.verify_vectors(prev.s.CACHE/'cpu.npz',*data[-2:])
    folds=np.arange(len(y))%5
    low=[]
    for i,bag in enumerate(data[1]):
        with np.load(CACHE/'browser26'/f'{i}.npz') as a,np.load(ROOT/'rerun_v19/embeddings'/f'{i}.npz') as b:
            np.testing.assert_array_equal(a['ids'],b['ids'])
            idx=np.isfinite(b['hi'][:,0]).all(1)&np.isfinite(b['lo'][:,0]).all(1)
            x=a['full'][idx]
            assert x.shape==bag.shape and np.isfinite(x).all()
            low.append(x)
    old=np.full(len(y),np.nan)
    raw=old.copy()
    gap=old.copy()
    status=Counter()
    def observe(i,base,h,z):
        decision=prev.m.decision((base,),h,low[i],masks[i])
        status[decision['status']]+=1
        if decision['v26'] is not None:old[i]=decision['v26']
        x=prev.v.transform(low[i],base['bases'])
        def score(ix):return prev.m.raw(h,x[ix],masks[i][ix])[1]
        raw[i]=score(slice(None))
        if len(x)==4:gap[i]=np.mean([abs(score(a)-score(b)) for a,b in prev.PAIRS])
    replay=prev.evaluate(data,masks,prev.old.differences(*data[-2:]),folds,vec,observer=observe)
    with np.load(ROOT/'rerun_v26/outline_oof.npz') as d:
        np.testing.assert_allclose(replay[0][:,0],d['raw'][:,2],atol=1e-7)
        original=d['passed'][:,2]
    with np.load(CACHE/'oof.npz') as a:
        new=a['full'];base=a['base'];delta=a['gap'];single=a['single']
    same=np.isfinite(old)&np.isfinite(new)
    four=same&np.isfinite(gap)&np.isfinite(delta)
    fixed=original&np.isfinite(new)
    common4=fixed&np.isfinite(gap)&np.isfinite(delta)
    res=dict(offered=len(y),v26_status=dict(status),v26=metrics(old,y,f,base),v27=metrics(new,y,f,base),
             gained=metrics(new,y,f,base,mask=~np.isfinite(old)),lost=int((~np.isfinite(new)&np.isfinite(old)).sum()),
             common26=metrics(old,y,f,base,mask=same),common27=metrics(new,y,f,base,mask=same),
             diagnostic26_fixed=metrics(raw,y,f,base,mask=fixed),diagnostic27_fixed=metrics(new,y,f,base,mask=fixed))
    for key,ix in [('matched_pairs',four),('fixed_pairs',common4)]:
        res[key]=dict(n=int(ix.sum()))
        if ix.any():res[key].update(v26=gap[ix].mean(),v27=delta[ix].mean())
    both=np.isfinite(single)&np.isfinite(new)
    res['paired']=dict(
        mae=paired_summary(abs(old[same]-y[same]),abs(new[same]-y[same])),
        gap=paired_summary(gap[four],delta[four]),
        set_minus_first_mae=paired_summary(abs(single[both]-y[both]),abs(new[both]-y[both])))
    save('resolution_results.json',res)
    print(status,res['matched_pairs'],res['fixed_pairs'])

if __name__=='__main__':run()
