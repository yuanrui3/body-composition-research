"""Paired estimates of frame-count sensitivity. One observation per adult per comparison."""
from frame_count28 import trajectory,np,m,v,s,CACHE,os
from study28 import paired_summary,save

def compare(a,b,y,g):
    left=g&np.isfinite(a)
    right=g&np.isfinite(b)
    ok=left&right
    info=dict(offered=g.sum(),first=left.sum(),second=right.sum(),both=ok.sum(),
              lost=(left&~right).sum(),gained=(right&~left).sum())
    if ok.sum()<5:return info
    e0=abs(a[ok]-y[ok])
    e1=abs(b[ok]-y[ok])
    info.update(before=e0.mean(),after=e1.mean(),delta=(e1-e0).mean(),
                improved_over_one=((e0-e1)>1).sum(),worse_over_one=((e1-e0)>1).sum(),
                improved=(e1<e0).sum(),worse=(e1>e0).sum(),mean_movement=abs(a[ok]-b[ok]).mean())
    if ok.sum()>=10:info['paired']=paired_summary(e0,e1)
    return info

def cohort(trace,counts,y,f):
    out={}
    for size in (4,8,12):
        steps=np.array([k for k in (1,2,4,6,8,10,12) if k<=size])
        offered=counts>=size
        points=trace[:,steps-1,0]
        same=offered&np.isfinite(points).all(1)
        e=abs(points[same]-y[same,None])
        shifts=abs(np.diff(points[same],axis=1))
        out[str(size)]=dict(steps=steps,offered=offered.sum(),coverage=np.isfinite(points[offered]).sum(0),
              matched=same.sum(),mae=e.mean(0),admitted=trace[same][:,steps-1,1].mean(0),
              below5=(e<5).sum(0),mean_shift_from_previous=shifts.mean(0),
              p90_shift_from_previous=np.quantile(shifts,.9,axis=0))
    tests={}
    for j,k in ((1,4),(1,8),(2,4),(4,8),(4,12),(8,12),(4,None)):
        g=counts>4 if k is None else counts>=k
        p=trace[:,j-1,0]
        q=trace[np.arange(len(counts)),counts-1,0] if k is None else trace[:,k-1,0]
        tests[f'{j}_to_{k or "all"}']={name:compare(p,q,y,g&group) for name,group in
                                      [('overall',g),('women',f),('lean',f&(y<20))]}
    return dict(fixed=out,comparisons=tests)

def main():
    _,y,f=s.load()
    with np.load(CACHE/'frame_count.npz') as a:
        scores,counts=a['scores'],a['counts']
    assert scores.shape==(106,2,20,2) and counts.sum()==952
    ref=scores[np.arange(len(y)),1,np.minimum(counts,4)-1,0]
    with np.load(CACHE/'oof.npz') as old:
        np.testing.assert_allclose(ref[np.isfinite(ref)],old['full'][np.isfinite(ref)],atol=1e-6)
    out={name:cohort(scores[:,i],counts,y,f) for i,name in enumerate(('playback','spread'))}
    out.update(people=len(y),screened=counts.sum(),reproduced_points=np.isfinite(ref).sum())
    save('scaling_results',out)
    for tag in ('playback','spread'):
        print(tag,out[tag]['fixed'])
        for k,r in out[tag]['comparisons'].items():
            print(k,r['overall'])


if __name__=='__main__':
    os.umask(0o077)
    main()
