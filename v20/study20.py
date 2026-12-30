"""Participant-disjoint tests of region and pair supervision with nested vote simulations."""
from pathlib import Path
from collections import Counter
import os,json,sys
import numpy as np
import regions
sys.path.insert(0,str(regions.ROOT/"v19"))
import study19
import model20 as M

ROOT=regions.ROOT
HERE=Path(__file__).resolve().parent
CACHE=ROOT/'rerun_v20'
SOURCE=Path(os.environ.get('BODY_SOURCE',Path.home()/'Downloads'))
save=study19.study18.save
VARIANTS={'global':(1,False),'global_rank':(1,True),'regional':(6,False),'v20':(6,True)}


def load():
    legacy,y,f=study19.load_bags(SOURCE)
    bags=[]
    for i,a in enumerate(legacy):
        with np.load(CACHE/'embeddings'/f'{i}.npz') as d, np.load(ROOT/'rerun_v19/embeddings'/f'{i}.npz') as ref:
            np.testing.assert_array_equal(d['ids'],ref['ids'])
            np.testing.assert_allclose(d['hi'],a[1,:,0],rtol=0,atol=1e-6,equal_nan=True)
            features=np.concatenate([d['hi'][:,None,:],d['lo']],axis=1)
        matched=np.isfinite(a[:,:,0]).all((0,2))
        if not np.isfinite(features[matched]).all(): raise ValueError('Incomplete region on matched frame')
        bags.append(features[matched])
    return legacy,bags,y,f


def train_reference(legacy,y,mask):
    bags=[a[0,np.isfinite(a[0,:,0]).all(-1),0] for a in legacy]
    tr=np.flatnonzero(mask & np.array([len(b)>=2 for b in bags]))
    return study19.study18.fit([bags[i] for i in tr],y[tr])


def gated(x,y,r,rank,reference):
    w=M.fit(x[:,:r],y,rank)
    for k in ('direction','min_sim','bounds'):
        w[k]=reference[k]
    return w


def simulate(x,y,folds):
    # Inner OOF only. Outer fold labels never enter the simulated rater.
    clean,noisy=Counter(),Counter()
    rng=np.random.default_rng(2011)
    for f in np.unique(folds):
        train=folds!=f
        w=M.fit(x[train],y[train])
        for i in np.flatnonzero(~train):
            p=M.raw(w,x[i])
            vote='low' if p<y[i]-2 else 'high' if p>y[i]+2 else 'right'
            clean[M.band(p)+'/'+vote]+=1
            if rng.random()<.30: vote=str(rng.choice(M.VOTES))
            noisy[M.band(p)+'/'+vote]+=1
    return clean,noisy


def summary(pred,y,mask):
    valid=mask&np.isfinite(pred)
    err=pred[valid]-y[valid]
    if not len(err): return {'n':0}
    ids=np.flatnonzero(valid)
    i,j,sign=M.pairs(y[valid])
    same=ids[i]%5==ids[j]%5
    order=sign[same]*(pred[ids[i[same]]]-pred[ids[j[same]]])
    return dict(n=len(err),mae=np.abs(err).mean(),bias=err.mean(),below5=int((abs(err)<5).sum()),
                order_correct=int((order>0).sum()),pairs=len(order))


def compare(pred,y,mask):
    common=mask & np.isfinite(np.stack(list(pred.values()))).all(0)
    out={k:summary(v,y,common) for k,v in pred.items()}
    return dict(offered=int(mask.sum()),common=int(common.sum()),scores=out,
                delta=study19.study18.report(abs(pred['v20'][common]-y[common]),abs(pred['v19'][common]-y[common])))


def groups(y,f):
    return {'all':np.ones(len(y),bool),'women':f,'women_below20':f&(y<20),
            'men':~f,'lean_combined':np.where(f,y<20,y<10)}


def main():
    os.umask(0o077)
    legacy,bags,y,f=load()
    eligible=np.array([len(b)>=2 for b in bags])
    centroids=np.array([b.mean(0) if len(b) else np.full((6,1024),np.nan) for b in bags])
    folds=np.arange(len(y))%5
    raw={k:np.full(len(y),np.nan) for k in ['v19',*VARIANTS,'ideal_votes','noisy_votes']}
    pred={k:v.copy() for k,v in raw.items()}
    for fold in range(5):
        tr=(folds!=fold)&eligible
        w19=train_reference(legacy,y,folds!=fold)
        models={k:gated(centroids[tr],y[tr],r,rank,w19) for k,(r,rank) in VARIANTS.items()}
        ideal,noisy=simulate(centroids[tr],y[tr],folds[tr])
        for i in np.flatnonzero((folds==fold)&eligible):
            a=bags[i][:,0]
            pred['v19'][i]=regions.rgb18.predict(w19,a)
            z=(a-w19['center']) @ w19['proj']
            weights=study19.study18.softmax(z @ w19['query'])
            raw['v19'][i]=w19['mean']+w19['sd']*((weights @ z) @ w19['beta']+w19['bias'])
            for name,w in models.items():
                r=VARIANTS[name][0]
                raw[name][i]=M.raw(w,centroids[i,:r])
                pred[name][i]=M.compare(w,bags[i][:,:r])[0]
            for tag,counts in [('ideal_votes',ideal),('noisy_votes',noisy)]:
                raw[tag][i]=M.adjust(raw['v20'][i],counts)
                if np.isfinite(pred['v20'][i]) and w19['bounds'][0]<=raw[tag][i]<=w19['bounds'][1]:
                    pred[tag][i]=raw[tag][i]
    ref=study19.evaluate(legacy,y)[0]
    np.testing.assert_allclose(pred['v19'],np.where(np.isfinite(ref[:,0]),ref[:,1],np.nan),atol=1e-6)
    base={k:pred[k] for k in ('v19',*VARIANTS)}
    result=dict(offered=len(y),complete_sets=int(eligible.sum()),frames=sum(map(len,bags)),
                coverage={k:int(np.isfinite(v).sum()) for k,v in base.items()},
                paired={k:compare(base,y,mask) for k,mask in groups(y,f).items()},
                before_gates={k:compare({n:raw[n] for n in base},y,m) for k,m in groups(y,f).items()},
                feedback_simulation={k:compare({n:pred[n] for n in ('v19','v20','ideal_votes','noisy_votes')},y,m)
                                     for k,m in groups(y,f).items()})
    result['ablation_deltas']={}
    valid=np.isfinite(np.stack(list(pred.values()))).all(0)
    for group,mask in groups(y,f).items():
        use=valid&mask
        error={k:abs(p[use]-y[use]) for k,p in pred.items()}
        result['ablation_deltas'][group]={
            a+'_minus_'+b:study19.study18.report(error[a],error[b])
            for a,b in [('global','v19'),('regional','global'),('v20','regional'),
                        ('v20','global'),('ideal_votes','v20'),('noisy_votes','v20')]}
    for k,vs in result['paired'].items():
        print(k,vs['common'],{n:round(s['mae'],3) for n,s in vs['scores'].items()},vs['delta'])
    print('coverage',result['coverage'])
    w=gated(centroids[eligible],y[eligible],6,True,regions.rgb18.load())
    for name,obj in [('weights.json',w),('results.json',result)]:
        save(CACHE/name,obj)
        (CACHE/name).chmod(0o600)
    np.savez(CACHE/'heldout.npz',**pred)


if __name__=='__main__':
    main()
