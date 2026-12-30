"""Nested adult-held-out validation and repeated fold sensitivity."""
import json,os
import numpy as np
import model22 as m
import study21 as s
from learn import basis
from data21 import differences

M=m.base.M
NAMES=('v21','v22','unweighted','subtract2')


def projection(d,tr):
    return np.stack([basis(d[tr,r].reshape(-1,d.shape[-1]))[0] for r in range(6)]).astype(float)


def evaluate(data,d,folds,original=None):
    legacy,bags,y,f,c,first,styles=data
    ok=np.isfinite(first[:,0]).all(1)
    ref_ok=np.array([np.isfinite(a[0,:,0]).all(-1).sum()>=2 for a in legacy])
    n=len(y)
    raw=np.full((n,4),np.nan)
    scores=raw.copy()
    probe=np.full((n,2,2),np.nan)
    # Each unordered fold pair gives the inner predictions in both directions.
    inner=np.full((5,n),np.nan)
    for a in range(5):
        for b in range(a+1,5):
            tr=ok&(folds!=a)&(folds!=b)
            vec=projection(d,tr)
            x=represent(bags,vec,ok)
            base=M.fit(x[tr],y[tr])
            for omit,held in ((a,b),(b,a)):
                for i in np.flatnonzero(ok&(folds==held)):
                    inner[omit,i]=M.raw(base,x[i])
    oof=np.full(n,np.nan)
    for a in range(5):
        tr=(folds!=a)&ok
        held=(folds==a)&ok
        assert not np.isfinite(inner[a,held]).any()
        vec=projection(d,tr) if original is None else original[a,:6]
        x=represent(bags,vec,ok)
        ref=y[(folds!=a)&ref_ok]
        base=m.base.fit(x[tr],y[tr],vec,styles[tr,:6],[ref.min(),ref.max()])
        w=m.fit(x[tr],inner[a,tr],y[tr],m.targets(y[tr],f[tr]))
        equal=m.fit(x[tr],inner[a,tr],y[tr],np.ones(tr.sum()))
        for i in np.flatnonzero(held):
            p=M.raw(base,x[i])
            oof[i]=p
            raw[i]=[p,m.adjust(w,x[i:i+1],[p])[0],m.adjust(equal,x[i:i+1],[p])[0],p-2]
            if original is not None:
                pair=m.decision(base,w,bags[i])
                shots=m.base.transform(np.stack((first[i,:6],styles[i,:6,-1])),vec)
                probe[i]=[m.raw_pair(base,w,z) for z in shots]
            if m.base.support(base,x[i,0]) and ref.min()<=p<=ref.max():
                use=(raw[i]>=ref.min())&(raw[i]<=ref.max())
                scores[i,use]=raw[i,use]
            if original is not None:
                np.testing.assert_allclose(scores[i,:2],np.array([pair['v21'],pair['v22']],float),atol=1e-6,equal_nan=True)
    if original is not None:
        full=m.base.load(m.ROOT/'rerun_v21/cpu/full.npz')
        x=represent(bags,full['bases'],ok)
        w=m.fit(x[ok],oof[ok],y[ok],m.targets(y[ok],f[ok]))
        m.save(w,full,m.PRIVATE/'correction.npz')
    return scores,raw,probe


def represent(bags,vec,ok):
    x=np.full((len(bags),6,1024),np.nan)
    for i in np.flatnonzero(ok): x[i]=m.base.transform(bags[i],vec).mean(0)
    return x


def groups(y,f,p):
    return dict(all=np.ones(len(y),bool),women=f,lean_women=f&(y<20),other_women=f&(y>=20),
                men=~f,women_predicted_low=f&(p<20),women_predicted_20_25=f&(p>=20)&(p<25))


def metrics(p,y):
    e=p-y
    return dict(n=len(e),mae=abs(e).mean(),bias=e.mean(),over=int((e>0).sum()),below5=int((abs(e)<5).sum()))


def summarize(scores,y,f):
    out={}
    for name,mask in groups(y,f,scores[:,0]).items():
        common=mask&np.isfinite(scores[:,:2]).all(1)
        if not common.any():continue
        diff=scores[common,1]-scores[common,0]
        row=dict(coverage=np.isfinite(scores[mask,:2]).sum(0),
                 lowered=int((diff<0).sum()))
        for k,version in enumerate(NAMES):
            use=common&np.isfinite(scores[:,k])
            if use.any(): row[version]=metrics(scores[use,k],y[use])
        row['mae_change']=s.study.study19.study18.report(abs(scores[common,1]-y[common]),abs(scores[common,0]-y[common]))
        row['bias_change']=s.study.study19.study18.report(diff,np.zeros_like(diff))
        out[name]=row
    return out


def main():
    os.umask(0o077)
    m.PRIVATE.mkdir(mode=0o700,exist_ok=True)
    data=s.load()
    _,_,y,f,_,first,styles=data
    d=differences(first,styles)
    original,_,_=s.verify_vectors(s.CACHE/'cpu.npz',first,styles)
    scores,raw,probe=evaluate(data,d,np.arange(len(y))%5,original)
    prev=json.loads((s.CACHE/'cpu/results.json').read_text())['full']
    for name,mask in groups(y,f,scores[:,0]).items():
        k='women_below20' if name=='lean_women' else name
        if k in prev['paired']:
            valid=mask&np.isfinite(scores[:,0])
            a=metrics(scores[valid,0],y[valid])
            for metric,val in a.items():
                if metric!='over': np.testing.assert_allclose(val,prev['paired'][k]['v21'][metric],atol=1e-6)
    out=dict(offered=len(y),coverage=np.isfinite(scores).sum(0),paired=summarize(scores,y,f),before_gates=summarize(raw,y,f))
    dr=abs(probe[:,1]-probe[:,0])
    out['shift']=np.nanmean(dr,axis=0)
    np.testing.assert_allclose(out['shift'][0],prev['stress']['all']['drift'][1],atol=1e-6)
    np.savez(m.PRIVATE/'oof.npz',scores=scores,raw=raw)
    for k,row in out['paired'].items():print(k,row['v21'],row['v22'],flush=True)
    s.study.save(m.PRIVATE/'primary.json',out)
    repeats=[]
    for k in range(10):
        folds=np.random.default_rng(2200+k).permutation(len(y))%5
        p,raw,_=evaluate(data,d,folds)
        repeats.append(summarize(p,y,f))
        print('Repeat',k+1,flush=True)
    out['repeated']={}
    for key in out['paired']:
        a=[r[key] for r in repeats if key in r]
        ds=np.array([[r[z]['mae'],r[z]['bias'],r[z]['n']] for r in a for z in ('v21','v22')]).reshape(-1,2,3)
        out['repeated'][key]=dict(count=len(a),mae=ds[:,:,0].mean(0),bias=ds[:,:,1].mean(0),
             min_common=int(ds[:,0,2].min()),max_common=int(ds[:,0,2].max()),
             lower_mae=int((ds[:,1,0]<ds[:,0,0]).sum()),lower_abs_bias=int((abs(ds[:,1,1])<abs(ds[:,0,1])).sum()))
    s.study.save(m.PRIVATE/'results.json',out)
    print('Repeats',out['repeated']['lean_women'])


if __name__=='__main__':main()
