"""Post-hoc diagnostic. Compare the same regional inputs in every view of one person."""
import numpy as np
from study26 import evaluate,visibility,m,s,old,PAIRS,report


def check(data,vec,outline):
    bags,y,f=data[1:4]
    masks,_=visibility(bags,outline)
    tag='outline_' if outline else ''
    with np.load(m.PRIVATE/(tag+'oof.npz')) as cache:
        fixed=cache['passed'][:,:2].all(1)
        original=cache['raw'][:,2]
        gap=cache['gap'][:,2]
    locked=np.full_like(original,np.nan)
    difference=locked.copy()
    support=np.zeros(len(y),bool)
    def observe(i,base,h,z):
        shared=np.broadcast_to(masks[i].all(0),masks[i].shape)
        if shared[0].sum()<2:return
        def score(j):return m.raw(h,z[j],shared[j])[1]
        locked[i]=score(slice(None))
        support[i]=m.decision((base,),h,bags[i],shared)['status']=='supported'
        if len(z)==4:
            difference[i]=np.mean([abs(score(a)-score(b)) for a,b in PAIRS])
    a=evaluate(data,masks,old.differences(*data[-2:]),np.arange(len(y))%5,vec,observer=observe)
    np.testing.assert_allclose(a[0][:,0],original,atol=1e-7)
    ok=fixed&np.isfinite(locked)
    four=ok&np.isfinite(difference)
    lean=ok&f&(y<20)
    def compare(a,b,group):
        return dict(n=int(group.sum()),dynamic=a[group].mean(),shared=b[group].mean(),
                    paired=report(b[group],a[group]))
    return dict(lost=int((fixed&~support).sum()),changed=int(sum(not x.all(0).all() and
                np.any(x!=x[:1]) for x,keep in zip(masks,fixed) if keep)),
                gap=compare(gap,difference,four),mae=compare(abs(original-y),abs(locked-y),ok),
                lean=compare(abs(original-y),abs(locked-y),lean))


if __name__=='__main__':
    data=s.load()
    vec,_,_=s.verify_vectors(s.CACHE/'cpu.npz',*data[-2:])
    result={name:check(data,vec,rule) for name,rule in [('primary',False),('outline',True)]}
    s.study.save(m.PRIVATE/'shared_results.json',result)
