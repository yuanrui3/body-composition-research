"""Replay unchanged v24 and v26 heads on v27's 960-pixel comparison inputs."""
from view28 import ROOT,CACHE,np
from study27 import prev
import study24 as t
from itertools import combinations
import os

def main():
    os.umask(0o077)
    data=prev.s.load()
    y,f=data[2:4]
    masks,_=prev.visibility(data[1],True)
    vec,_,_=prev.s.verify_vectors(prev.s.CACHE/'cpu.npz',*data[-2:])
    folds=np.arange(len(y))%5
    low=[]
    for i,bag in enumerate(data[1]):
        with np.load(ROOT/'rerun_v27/browser26'/f'{i}.npz') as a,np.load(ROOT/'rerun_v19/embeddings'/f'{i}.npz') as b:
            np.testing.assert_array_equal(a['ids'],b['ids'])
            x=a['full'][np.isfinite(b['hi'][:,0]).all(1)&np.isfinite(b['lo'][:,0]).all(1)]
            assert x.shape==bag.shape and np.isfinite(x).all()
            low.append(x)
    out=np.full((len(y),2),np.nan)
    def observe(i,base,h,z):
        val=prev.m.decision((base,),h,low[i],masks[i])['v26']
        if val is not None:out[i,1]=val
    d=prev.old.differences(*data[-2:])
    replay=prev.evaluate(data,masks,d,folds,vec,observer=observe)
    np.testing.assert_allclose(replay[0][:,0],np.load(ROOT/'rerun_v26/outline_oof.npz')['raw'][:,2],atol=1e-7)
    bags=data[1]
    ok=np.array([len(b)>=2 for b in bags])
    ref=np.array([np.isfinite(a[0,:,0]).all(-1).sum()>=2 for a in data[0]])
    inner=np.full((5,len(y)),np.nan)
    for a,b in combinations(range(5),2):
        train=ok&(folds!=a)&(folds!=b)
        basis=t.old.projection(d,train)
        head=t.bases(bags,train,basis,y)[-1]
        for outer,held in ((a,b),(b,a)):
            for i in np.flatnonzero(ok&(folds==held)):
                inner[outer,i]=t.v.M.raw(head,t.v.transform(bags[i],basis).mean(0))
    check=np.load(ROOT/'rerun_v24/oof.npz')
    for k in range(5):
        train=ok&(folds!=k)
        basis=vec[k,:6]
        _,x,parent,head=t.bases(bags,train,basis,y)
        yr=y[ref&(folds!=k)]
        parent.update(bases=basis,bounds=[yr.min(),yr.max()])
        parent['direction'],parent['min_sim']=t.v.rule(x[:,0])
        cor=t.m.prior.fit(x,inner[k,train],y[train],t.m.prior.targets(y[train],f[train]))
        for i in np.flatnonzero(ok&(folds==k)):
            model=(parent,head,cor)
            np.testing.assert_allclose(t.m.raw(model,t.v.transform(bags[i],basis).mean(0))[1],check['raw'][i,3],atol=1e-6)
            val=t.m.decision(model,low[i])['v24']
            if val is not None:out[i,0]=val
    np.save(CACHE/'references.npy',out)
    print(np.isfinite(out).sum(0))
if __name__=='__main__':main()
