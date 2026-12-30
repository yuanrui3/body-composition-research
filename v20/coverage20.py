"""Exploratory partial-photo study. Only compute support counts on field images."""
import numpy as np
import study20 as study
import model20 as model
import partial20 as partial


def support(train):
    if len(train)<12:
        return None
    d=train.mean(0)
    d=d/np.linalg.norm(d)
    return d,float((train @ d).min())


def passes(x,rule):
    if rule is None:
        return np.zeros(x.shape[:-1],bool)
    d,threshold=rule
    return (x @ d)>=threshold


def metric(mask,p,base,y):
    n=int(mask.sum())
    if n<5: return {'n':n}
    a=abs(p[mask]-y[mask])
    b=abs(base[mask]-y[mask])
    return dict(n=n,mae=float(a.mean()),constant_mae=float(b.mean()),
                bias=float((p[mask]-y[mask]).mean()),below5=int((a<5).sum()))


def studio(x,prior,y,f):
    ok=np.isfinite(x).all(-1)
    p=np.full(len(y),np.nan)
    base=p.copy()
    for fold in range(5):
        held=np.arange(len(y))%5==fold
        tr=ok&~held
        rule=support(x[tr])
        if rule is None: continue
        w=model.fit(x[tr,None,:],y[tr])
        for i in np.flatnonzero(held&ok&passes(x,rule)):
            val=model.raw(w,x[i,None,:])
            if w['bounds'][0]<=val<=w['bounds'][1]:
                p[i]=val
                base[i]=y[tr].mean()
    accepted=np.isfinite(p)
    return dict(offered=len(y),prior_geometry=int(prior.sum()),anchor=int(ok.sum()),
                combined=int((accepted|prior).sum()),alone=metric(accepted,p,base,y),
                extra=metric(accepted&~prior,p,base,y),women=metric(accepted&f,p,base,y),
                lean_women=metric(accepted&f&(y<20),p,base,y))


def field(a,rules):
    found=np.isfinite(a).all(-1)
    both=found.all(1)
    supported=np.stack([passes(a[:,:,i],r) for i,r in enumerate(rules)],axis=-1)
    # The same anchor has to pass at both sizes.
    return dict(offered=len(a),native=int(found[:,0].any(1).sum()),
                resized=int(found[:,1].any(1).sum()),repeated=int(both.any(1).sum()),
                upper_lower=both.sum(0).tolist(),support_native=int(supported[:,0].any(1).sum()),
                support_repeated=int(supported.all(1).any(1).sum()),
                support_by_anchor=supported.all(1).sum(0).tolist())


def distinguish(studio,field):
    """Can a held-out upper-body feature reveal the source even after geometry?"""
    a=studio[np.isfinite(studio).all(-1)]
    b=field[np.isfinite(field).all((1,2)),0]
    result=dict(studio=len(a),ara=len(b))
    if min(len(a),len(b))<12: return result
    wins=total=0
    for fold in range(5):
        ia=np.arange(len(a))%5==fold
        ib=np.arange(len(b))%5==fold
        d=b[~ib].mean(0)-a[~ia].mean(0)
        gap=(b[ib] @ d)[:,None]-(a[ia] @ d)[None,:]
        wins+=int((gap>0).sum())+.5*int((gap==0).sum())
        total+=gap.size
    result['within_fold_auc']=wins/total
    return result


def stress(a,rules):
    with np.load(partial.CACHE/'stress.npz') as d:
        idx,z=d['idx'],d['features']
    same=np.isfinite(a).all((1,3))
    np.testing.assert_array_equal(idx,np.flatnonzero(same.any(1)))
    prior=np.stack([passes(a[idx,:,i],r).all(1) for i,r in enumerate(rules)],axis=1)
    out=dict(original_repeat=len(idx),original_supported=int(prior.any(1).sum()))
    for j,name in enumerate(('dim_jpeg','central_block')):
        found=np.isfinite(z[:,j]).all(-1)&same[idx]
        kept=np.stack([passes(z[:,j,i],r) for i,r in enumerate(rules)],axis=1)
        out[name]=dict(geometry=int(found.any(1).sum()),support=int((kept&prior).any(1).sum()))
    return out


def main():
    _,y,f=study.study19.load_bags(study.SOURCE)
    features,prior=[],[]
    for i in range(len(y)):
        with np.load(partial.CACHE/'embeddings'/f'{i}.npz') as d:
            features.append(d['hi'][0])
            prior.append(d['lo'][0])
    features,prior=np.array(features),np.array(prior,bool)
    out=dict(studio={},field={},anchor_training={})
    rules=[]
    for j,name in enumerate(partial.NAMES):
        # Choose a single predefined anchor per scenario, irrespective of BIA.
        x=features[:,j,int(name=='lower')]
        out['studio'][name]=studio(x,prior[:,j],y,f)
        if j<2:
            train=x[np.isfinite(x).all(-1)]
            rule=support(train)
            rules.append(rule)
            out['anchor_training'][name]=dict(n=len(train),minimum=None if rule is None else rule[1])
    for key in ('ara',):
        with np.load(partial.CACHE/(key+'.npz')) as d:
            out['field'][key]=field(d['features'],rules)
            if key=='ara':
                out['domain_check']=distinguish(features[:,0,0],d['features'][:,:,0])
                out['stress']=stress(d['features'],rules)
    print(out)
    study.save(study.CACHE/'coverage.json',out)


if __name__=='__main__': main()
