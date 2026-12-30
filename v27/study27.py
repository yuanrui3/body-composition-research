"""Person-disjoint study of full views, actual crops and complementary sets."""
import sys,os,json
from itertools import combinations
import numpy as np
import model27 as m
from regions27 import ROOT,CACHE,NAMES,G
sys.path.insert(0,str(ROOT/'v26'))
import study26 as prev
import coverage20 as cov

def load():
    _,_,y,f=prev.s.study.load()
    groups=[]
    for i in range(len(y)):
        with np.load(CACHE/'studio'/f'{i}.npz') as d,np.load(ROOT/'rerun_v20/embeddings'/f'{i}.npz') as old:
            np.testing.assert_array_equal(d['ids'],old['ids'])
            groups.append((d['full'],d['crops']))
    return groups,y,f

def cases(group):
    full,c=group
    out=dict(full=full,single=full[:1],upper=c[0,0:1],lower=c[0,1:2],portrait=c[0,2:3])
    if len(full)>1:
        out['complement']=np.stack([c[0,0],c[1,1]])
        out['disjoint']=full[:2].copy()
        out['disjoint'][0,2:]=0
        out['disjoint'][1,:2]=0
    return out

def held_scores(model,group):
    # One residual at most per person and tier. Prefer actual crops over masked views.
    data=cases(group)
    order=['full','upper','lower','portrait','single','complement']
    rows={}
    for tag in order:
        if tag not in data:continue
        row,t,n=m.evidence(model,data[tag])
        if t>=0 and t not in rows:rows[t]=m.readout(model,row)
    return rows

def calibrate(model,results):
    widths=[];allowed=[];report={}
    for t,key in enumerate(m.TIERS):
        pairs=np.array([r[t] for r in results if t in r])
        n=len(pairs)
        if n:
            ae=np.abs(pairs[:,0])
            mae=ae.mean()
            base=np.abs(pairs[:,1]).mean()
            width=np.sort(ae)[min(n-1,int(np.ceil(.9*(n+1)))-1)]
        else:mae=base=None; width=100.
        allowed.append(n>=20 and mae<base)
        widths.append(max(.1,width))
        report[key]=dict(n=n,mae=mae,constant=base,allowed=bool(allowed[-1]),width=width if n else None)
    # Partial evidence cannot imply a narrower band than the combined tier.
    if allowed[0]:widths[1:]=[max(x,widths[0]) for x in widths[1:]]
    model.update(width=np.array(widths),allowed=np.array(allowed,dtype=bool))
    return report

def crossfit(groups,y,folds,lean=None):
    answers=[[] for _ in range(6)]
    def fit(ix):return m.fit([groups[i] for i in ix],y[ix],None if lean is None else lean[ix])
    def residuals(h,test,mean):
        return [{k:(p-y[i],mean-y[i]) for k,p in held_scores(h,groups[i]).items()} for i in test]
    for a,b in combinations(range(5),2):
        train=np.flatnonzero((folds!=a)&(folds!=b))
        h=fit(train)
        for outer,inner in ((a,b),(b,a)):
            answers[outer].extend(residuals(h,np.flatnonzero(folds==inner),y[train].mean()))
    fits=[]
    for k in range(6):
        train=np.flatnonzero(folds!=k)
        h=fit(train)
        if k<5:answers[5].extend(residuals(h,np.flatnonzero(folds==k),y[train].mean()))
        cal=calibrate(h,answers[k])
        fits.append((h,cal))
    return fits

def metrics(p,y,f,base,band=None,mask=None):
    ok=np.isfinite(p)
    if mask is not None:ok &= mask
    def stat(g):
        g=ok&g
        n=int(g.sum())
        if n<5:return dict(n=n)
        error=p[g]-y[g]
        out=dict(n=n,mae=abs(error).mean(),bias=error.mean(),constant=abs(base[g]-y[g]).mean(),
                 below5=int((abs(error)<5).sum()))
        if band is not None:
            out.update(in_band=(abs(error)<=band[g]).mean(),half_width=band[g].mean())
        return out
    return {k:stat(v) for k,v in [('all',ok),('women',f),('lean',f&(y<20)),('other',f&(y>=20))]}

def study(groups,y,f,initial=False):
    folds=np.arange(len(y))%5
    fitted=crossfit(groups,y,folds,None if initial else f&(y<20))
    h,report=fitted[5]
    prefix='initial_' if initial else ''
    path=CACHE/(prefix+'model.npz')
    m.save(h,path)
    h=m.load(path)
    base=np.array([y[folds!=k].mean() for k in folds])
    keys=list(cases(next(g for g in groups if len(g[0])>1)))
    score,band=[{key:np.full(len(y),np.nan) for key in keys} for _ in range(2)]
    gap=np.full(len(y),np.nan)
    complementary=0
    for i,g in enumerate(groups):
        model=fitted[folds[i]][0]
        def evaluate(a):
            out=m.decide(model,a)
            if out['status']!='supported':return np.nan,np.nan
            row,t,n=m.evidence(model,a)
            return m.readout(model,row),model['width'][t]
        for key,a in cases(g).items():
            score[key][i],band[key][i]=evaluate(a)
            if key=='complement' and np.isfinite(score[key][i]) and m.evidence(model,a)[2]>1:
                complementary+=1
        if len(g[0])==4:
            gap[i]=np.mean([abs(evaluate(g[0][a])[0]-evaluate(g[0][b])[0]) for a,b in prev.PAIRS])
        np.testing.assert_equal(m.decide(h,g[0]),m.decide(fitted[5][0],g[0]))
    np.savez(CACHE/(prefix+'oof.npz'),**score,gap=gap,base=base)
    with np.load(ROOT/'rerun_v26/outline_oof.npz') as d:
        old=d['raw'][:,2];fixed=d['passed'][:,2];ogap=d['gap'][:,2]
    paired=fixed&np.isfinite(score['full'])
    four=paired&np.isfinite(ogap)&np.isfinite(gap)
    out=dict(n=len(y),tiers=report,folds=[a[1] for a in fitted[:5]],
             cases={k:metrics(score[k],y,f,base,band[k]) for k in keys},both_partial_views=complementary,match=dict(
             v26=metrics(old,y,f,base,mask=paired),v27=metrics(score['full'],y,f,base,mask=paired),
             lost=int((fixed&~paired).sum()),added=int((~fixed&np.isfinite(score['full'])).sum()),
             n_four=int(four.sum()),gap26=ogap[four].mean(),gap27=gap[four].mean()))
    return h,out

def ara(h,groups):
    with np.load(CACHE/'ara.npz') as d:x=d['x'];bad=d['ambiguous']
    a=np.load(CACHE/'baseline.npy')
    flags=m.quality(h,x.reshape(-1,*m.SHAPE)).reshape(299,2,-1)>0
    tiers=np.array([[m.tier(r) for r in pair] for pair in flags])
    accepted=(tiers>=0)&h['allowed'][tiers]
    shared=flags.all(1)
    same=np.array([m.tier(r) for r in shared])
    same_ok=accepted.all(1)&(same>=0)&h['allowed'][same]
    def counts(valid):
        return dict(native=int(valid[:,0].sum()),resized=int(valid[:,1].sum()),both=int(valid.all(1).sum()))
    studio=np.stack([c[0,0,0] for full,c in groups])
    ok=studio[:,0]>0
    field=x[shared[:,0],:,0]
    def auc(sl):
        return cov.distinguish(studio[ok,sl].astype(float),field[:,:,sl].astype(float))
    return dict(n=len(a),v26_inputs=counts(a[:,:,1]),v26_torso_similarity=counts(a[:,:,1]&a[:,:,2]),
                v27_ambiguous=counts(bad),v27_geometry=counts(tiers>=0),v27_eligible=counts(accepted),
                common_evidence=int(same_ok.sum()),regions=shared.sum(0),native_tiers={k:int((tiers[:,0]==t).sum()) for t,k in enumerate(m.TIERS)},
                source_upper_rgb=auc(slice(1+G,None)),source_upper_geometry=auc(slice(1,1+G)))

def save(name,data):
    dst=CACHE/name
    dst.write_text(json.dumps(data,indent=2,allow_nan=False,default=lambda v:v.tolist())+'\n')

if __name__=='__main__':
    os.umask(0o077)
    groups,y,f=load()
    h,out=study(groups,y,f,'--initial' in sys.argv)
    out['ara']=ara(h,groups)
    save('initial_results.json' if '--initial' in sys.argv else 'results.json',out)
    print('Private refit complete. Run compare27.py and summary27.py after both fits.')
