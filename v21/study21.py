"""Participant-disjoint scoring and separate unseen-style sensitivity diagnostics."""
from pathlib import Path
from hashlib import sha256
import argparse,json,os
import numpy as np
from data21 import load,differences,CACHE,study,part
import model21 as m
import coverage20 as cov

HERE=Path(__file__).resolve().parent
M=m.M


def verify_vectors(path,first,styles):
    x=differences(first,styles)
    source=CACHE/'differences.npy'
    digest=sha256(source.read_bytes()).hexdigest()
    np.testing.assert_array_equal(np.load(source),x)
    with np.load(path) as d:
        assert str(d['digest'])==digest
        bases=d['bases'].astype(float)
        device=str(d['device'])
        ratios=d['energy']
    assert bases.shape==(6,7,24,1024)
    for fold in range(6):
        for r,b in enumerate(bases[fold]):
            np.testing.assert_allclose(b @ b.T,np.eye(len(b)),atol=1e-6)
            mask=(np.arange(len(x))%5!=fold)&np.isfinite(x[:,r]).all((1,2))
            a=x[mask,r].reshape(-1,1024).astype(float)
            ratio=np.sum((a @ b.T)**2)/np.sum(a*a)
            np.testing.assert_allclose(ratio,ratios[fold,r],atol=1e-6)
    return bases,device,ratios


def fit_fold(legacy,bags,y,centers,styles,bases,upper,fold):
    train=np.arange(len(y))%5!=fold
    if upper:
        x=centers[:,6:7]
        tr=train&np.isfinite(x).all((1,2))
        b=bases[6:]
        z=m.transform(x[tr],b)
        old=M.fit(x[tr],y[tr])
        old['direction'],old['min_sim']=m.rule(x[tr,0])
        s=styles[tr,6:7]
    else:
        x=centers[:,:6]
        b=bases[:6]
        tr=train&np.isfinite(x).all((1,2))
        z=np.stack([m.transform(bags[i],b).mean(0) for i in np.flatnonzero(tr)])
        ref=study.train_reference(legacy,y,train) if fold<5 else study.regions.rgb18.load()
        old=study.gated(x[tr],y[tr],6,True,ref)
        s=styles[tr,:6]
    return old,m.fit(z,y[tr],b,s,old['bounds'])


def paired(p,y,mask):
    common=mask&np.isfinite(p).all(0)
    if not common.any(): return dict(n=0)
    row=dict(n=int(common.sum()),v20=study.summary(p[0],y,common),v21=study.summary(p[1],y,common))
    row['difference']=study.study19.study18.report(*abs(p[::-1,common]-y[common]))
    return row


def summarize(p,probe,y,f):
    groups=study.groups(y,f)
    groups.pop('lean_combined')
    test=np.isfinite(probe).all((0,2))
    diff=np.abs(probe[:,:,0]-probe[:,:,1])
    out=dict(coverage=np.isfinite(p).sum(1),paired={},stress={})
    for key,g in groups.items():
        out['paired'][key]=paired(p,y,g)
        valid=g&test
        dr=diff[:,valid]
        out['stress'][key]=dict(n=int(valid.sum()),original_mae=np.abs(probe[:,valid,0]-y[valid]).mean(1),
          test_mae=np.abs(probe[:,valid,1]-y[valid]).mean(1),drift=dr.mean(1),
          drift_p90=np.quantile(dr,.90,axis=1),delta=study.study19.study18.report(*dr[::-1]))
    return out


def evaluate(legacy,bags,y,f,center,first,styles,bases,upper):
    p=np.full((2,len(y)),np.nan)
    probe=np.full((2,len(y),2),np.nan)
    raw=np.full_like(p,np.nan)
    sl=slice(6,7) if upper else slice(0,6)
    eligible=np.isfinite(first[:,sl]).all((1,2))
    for fold in range(6):
        old,w=fit_fold(legacy,bags,y,center,styles,bases[fold],upper,fold)
        for i in np.flatnonzero(eligible&(np.arange(len(y))%5==fold)):
            x=first[i,sl][None] if upper else bags[i]
            test=np.stack([first[i,sl],styles[i,sl,-1]])
            for j,model in enumerate((old,w)):
                xt=m.transform(x,w['bases']) if j else x
                mean=xt.mean(0)
                val=raw[j,i]=M.raw(model,mean)
                if m.support(model,mean[0]) and model['bounds'][0]<=val<=model['bounds'][1]:
                    p[j,i]=val
                shots=m.transform(test,w['bases']) if j else test
                probe[j,i]=[M.raw(model,a) for a in shots]
    if upper:
        assert np.isfinite(p[0]).sum()==75
        np.testing.assert_allclose(np.nanmean(abs(p[0]-y)),4.25396209174522,atol=1e-6)
    else:
        with np.load(study.CACHE/'heldout.npz') as previous:
            np.testing.assert_allclose(p[0],previous['v20'],rtol=0,atol=1e-6,equal_nan=True)
    out=summarize(p,probe,y,f)
    out['before_gates']=paired(raw,y,eligible)
    out['offered']=len(y)
    return out,old,w


def source_auc(center,field,bases):
    # Feature projection and domain direction never see their own test images.
    x=center[:,6]
    val=field[np.isfinite(field).all((1,2)),0]
    wins=np.zeros(2)
    count=0
    for fold in range(5):
        tr=np.isfinite(x).all(1)
        i=np.arange(len(x))%5==fold
        j=np.arange(len(val))%5==fold
        for k in range(2):
            a=m.project(x,bases[fold,6]) if k else x
            b=m.project(val,bases[fold,6]) if k else val
            d=b[~j].mean(0)-a[tr&~i].mean(0)
            delta=(b[j] @ d)[:,None]-(a[tr&i] @ d)[None,:]
            wins[k]+=int((delta>0).sum())+.5*int((delta==0).sum())
            if k==0: count+=delta.size
    return wins/count


def field_checks(center,bases,old,w):
    # The field part deliberately has no regression step.
    with np.load(part.CACHE/'ara.npz') as d: a=d['features'][:,:,0]
    with np.load(part.CACHE/'stress.npz') as d:
        idx=d['idx']
        stress=d['features'][:,:,0]
    same=np.isfinite(a).all((1,2))
    np.testing.assert_array_equal(np.flatnonzero(same),idx)
    assert a.shape==(299,2,1024) and len(idx)==80
    out=dict(n=len(a),geometry=int(same.sum()),domain_auc=source_auc(center,a,bases))
    for name,model in [('v20',old),('v21',w),('v21_expanded',w)]:
        fun=m.expanded if name=='v21_expanded' else m.support
        features=a if name=='v20' else m.project(a,w['bases'][0])
        s=stress if name=='v20' else m.project(stress,w['bases'][0])
        approved=fun(model,features)
        valid=approved.all(1)
        out[name]=dict(native=int(approved[:,0].sum()),repeated=int(valid.sum()),
            threshold=model['min_sim'],native_cosine_quantiles=np.nanquantile(features[:,0] @ model['direction'],[0,.5,1]),
            repeat_dim_jpeg_block=(fun(model,s)&valid[idx,None]).sum(0))
    assert out['v20']['repeated']==0
    return out


def main(path,output):
    os.umask(0o077)
    output.mkdir(parents=True,exist_ok=True)
    legacy,bags,y,f,center,first,styles=load()
    bases,device,ratio=verify_vectors(path,first,styles)
    result=dict(device=device,energy_fraction=ratio[-1])
    for upper,tag in enumerate(('full','upper')):
        out,old,w=evaluate(legacy,bags,y,f,center,first,styles,bases,upper)
        result[tag]=out
        print(tag,out['coverage'],out['paired']['all'],out['stress']['all'])
        m.save(output/(tag+'.npz'),w)
        model=m.load(output/(tag+'.npz'))
        np.testing.assert_allclose(w['bases'],model['bases'])
    result['field']=field_checks(center,bases,old,w)
    print(result['field'])
    study.save(output/'results.json',result)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('path',type=Path)
    cli.add_argument('output',type=Path)
    args=cli.parse_args()
    main(args.path,args.output)
