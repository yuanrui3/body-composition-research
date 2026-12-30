"""Paired replay of v28 and v29 using the same frozen folds and inputs."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'v28'))
from frame_count28 import np,m,v,s,CACHE,os,corrections,trajectory,spread
from study28 import save,paired_summary
from extract29 import all_ids
import model29 as new
from collections import Counter
PRIVATE=ROOT/'rerun_v29'
HERE=PRIVATE
MODES=('v28_first8','v28_full','stop_only','selection_only','v29')

def replay(h,coef,seq,reference=None):
    if reference is None:reference=trajectory(h,coef,seq)
    else:
        actual=trajectory(h,coef,seq)
        np.testing.assert_allclose(actual,reference[:len(actual)],atol=1.e-6)
    n=len(seq)
    def base(k):
        if k>len(reference):return [np.nan,k,0]
        p,used=reference[k-1]
        return [p,k,used]
    results=[base(min(8,n)),base(n)]
    reasons=[]
    def run(select,stop):
        state=new.Sampler(h,coef,select)
        for i,x in enumerate(seq):
            if x is None:return [np.nan,i+1,0],'ambiguous'
            out=state.push(x)
            if stop and state.pause:break
        row,used=v.pool(h,state.views,state.clips)
        p=v.predict(h,coef,row)[0] if 'pct' in out else np.nan
        if np.isfinite(p):assert round(float(p),2)==out['pct']
        return [p,i+1,len(used)],out['sampling'] if stop and state.pause else 'end'
    for select,stop in [(False,True),(True,False),(True,True)]:
        val,reason=run(select,stop)
        results.append(val)
        reasons.append(reason)
    return np.asarray(results),reasons[-1]

def studio():
    ids=all_ids()
    groups,y,f=s.load()
    folds=np.arange(len(y))%5
    lean=f&(y<20)
    fits=s.crossfit(groups,y,folds,lean)
    coefs=corrections(groups,y,folds,lean,fits)
    np.testing.assert_allclose(coefs[-1],v.load(m.load()))
    with np.load(CACHE/'frame_count.npz') as prior:
        ref=prior['scores']
        np.testing.assert_array_equal(prior['counts'],list(map(len,ids)))
    results=[[],[]]
    reasons=[[],[]]
    for i,(full,_) in enumerate(groups):
        k=folds[i]
        h=fits[k][0]
        name=f'{i}.npz'
        with np.load(m.CACHE/'studio'/name) as a,np.load(CACHE/'studio'/name) as b:
            original=a['ids'].tolist()
            np.testing.assert_array_equal(original,b['ids'])
            x={j:v.merge(h,l,r) for j,l,r in zip(original,full,b['extra'])}
        if len(ids[i])>len(full):
            with np.load(PRIVATE/'studio'/name) as d:
                for j,l,r,bad in zip(d['ids'],d['a'],d['b'],d['bad']):
                    x[j]=None if bad else v.merge(h,l,r)
        assert sorted(x)==ids[i]
        for a,order in enumerate([ids[i],spread(ids[i],original)]):
            arr,reason=replay(h,coefs[k],[x[j] for j in order],ref[i,a])
            results[a].append(arr)
            reasons[a].append(reason)
    results=np.asarray(results)
    np.savez(PRIVATE/'oof.npz',results=results,reasons=reasons)
    summary={}
    for name,rows,why in zip(('playback','spread'),results,reasons):
        stats={}
        for label,ix in [('all',np.ones(len(y),bool)),('women',f),('lean',lean),
                         ('other_women',f&~lean),('men',~f),('long',np.array(list(map(len,ids)))>8)]:
            a=rows[ix]
            target=y[ix]
            stats[label]=group(a,target)
        summary[name]=dict(groups=stats,reasons=dict(Counter(why)))
    primary=summary['playback']['groups']
    summary['review']=all(primary[label]['v29']['lost']==0 and primary[label]['v29']['change']<=margin
                           for label,margin in [('all',.2),('lean',.25)])
    save('results',summary,HERE)
    print('Review',summary['review'])
    for label in ['all','lean','long']:print(label,primary[label]['v29'])

def group(rows,y):
    base=rows[:,1,0]
    out={}
    for key,a in zip(MODES,rows.transpose(1,0,2)):
        p,checked,used=a.T
        ok=np.isfinite(p)&np.isfinite(base)
        info=dict(n=int(np.isfinite(p).sum()),lost=int((np.isfinite(base)&~ok).sum()),
                  checked=int(checked.sum()),used=int(used.sum()))
        if ok.sum()>=5:
            before,after=abs(base[ok]-y[ok]),abs(p[ok]-y[ok])
            info.update(mae=after.mean(),bias=(p[ok]-y[ok]).mean(),change=(after-before).mean(),
                        better_by_one=int((before-after>1).sum()),worse_by_one=int((after-before>1).sum()),
                        below5=int((after<5).sum()))
            if ok.sum()>=10:info['interval']=paired_summary(before,after)
        out[key]=info
    out['earlier']=int((rows[:,-1,1]<rows[:,1,1]).sum())
    out['fewer_used']=int((rows[:,3,2]<rows[:,1,2]).sum())
    return out


if __name__=='__main__':
    os.umask(0o077)
    PRIVATE.mkdir(exist_ok=True)
    studio()
