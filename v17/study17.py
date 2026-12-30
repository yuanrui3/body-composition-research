"""Evaluate set learning with disjoint people and a frozen BodyM auxiliary task."""
from pathlib import Path
import json,sys,os
from itertools import combinations
import numpy as np
from scipy.optimize import minimize
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/v) for v in ['v15','v7','v6']]
import train,oblique,silhouette,set17


def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda a:a.tolist())+'\n')


def optimize(params,objective,n):
    shapes=[v.shape for v in params]
    cuts=np.cumsum([v.size for v in params])[:-1]
    def pack(items):
        return np.concatenate([v.ravel() for v in items])
    def unpack(v):
        return [a.reshape(s) for a,s in zip(np.split(v,cuts),shapes)]
    def loss(p):
        val,grad=objective(*unpack(p))
        return val,pack(grad)
    r=minimize(loss,pack(params),method='L-BFGS-B',jac=True,options={'maxiter':n})
    if not np.isfinite(r.fun) or r.status not in (0,1):
        raise ValueError(r.message)
    return unpack(r.x)


def auxiliary():
    path=ROOT/'rerun_v18/aux.npz'
    if not path.exists():
        path.parent.mkdir(mode=0o700,exist_ok=True)
        groups,*_=silhouette.read_split(Path(os.environ.get('BODYM',silhouette.SOURCE)),'train',4)
        np.savez(path,front=np.vstack([v for v,_ in groups]),side=np.array([t for _,t in groups]),n=[len(v) for v,_ in groups])
    d=np.load(path)
    # Last 18 rows of the 24-band mask span 0.375 to 1.05 torso lengths.
    a=d['front'][:,6:].reshape(-1,6,3).mean(2)
    n=d['n']
    assert len(a)==4356 and len(n)==1603
    wt=np.repeat(1/(len(n)*n),n)
    mean=wt @ a
    z=np.clip((a-mean)/np.sqrt(wt @ (a-mean)**2),-3,3)
    y=np.repeat((d['side']-d['side'].mean(0))/d['side'].std(0),n,axis=0)
    rng=np.random.default_rng(1701)
    mask=rng.random(z.shape)>.33
    X=np.vstack([np.c_[z,np.ones_like(z)],np.c_[z*mask,mask]])
    y=np.vstack([y,y])
    wt=np.tile(wt,2)[:,None]/2
    def objective(W,b,V,c):
        h=np.tanh(X @ W+b)
        err=h @ V+c-y
        out=wt*err
        inner=(out @ V.T)*(1-h*h)
        loss=.5*np.sum(out*err)+.003*((W*W).sum()+(V*V).sum())
        return loss,[X.T @ inner+.006*W,inner.sum(0),h.T @ out+.006*V,out.sum(0)]
    W,b,_,_=optimize([rng.normal(0,.18,(12,8)),np.zeros(8),rng.normal(0,.18,(8,4)),np.zeros(4)],objective,120)
    return dict(encoder=W,offset=b)


def fit(rows,y,aux):
    x=np.vstack(rows)
    wt=np.repeat(1/(len(y)*np.array(list(map(len,rows)))),list(map(len,rows)))
    center=wt @ x
    w=dict(schema='v17-set-1',field_validated=False,mean=y.mean(),sd=y.std(),
           center=center,scale=np.sqrt(wt @ (x-center)**2),low=x.min(0),high=x.max(0),
           bounds=[y.min(),y.max()],**aux)
    # Half of the mass is on full profiles, the other half on masked profiles.
    masks=np.array([[i in key for i in range(6)] for k in [6,3,4,5] for key in combinations(range(6),k)])
    by_mask=np.array([set17.inputs(np.where(masks[:,None,:],r,np.nan),w).mean(1) for r in rows])
    X=by_mask.reshape(-1,by_mask.shape[-1])
    wt=np.tile(np.r_[.5,np.full(len(masks)-1,.5/(len(masks)-1))],len(y))/len(y)
    w['avg']=wt @ X
    X=X-w['avg']
    Y=np.repeat((y-y.mean())/y.std(),len(masks))
    p=X.shape[1]
    ridge=np.linalg.solve((X.T*wt) @ X+.08*np.eye(p),X.T @ (wt*Y))
    rng=np.random.default_rng(1702)
    def objective(W,b,V,c,S):
        h=np.tanh(X @ W+b)
        mu,raw=(h @ V+c+X @ S).T
        lv=np.clip(raw,-2,2)
        e=mu-Y
        q=np.exp(-lv)
        loss=.5*wt @ (lv+q*e**2)+.04*sum(np.sum(t*t) for t in [W,V,S,b])
        grad=wt[:,None]*np.c_[q*e,.5*(1-q*e**2)*(abs(raw)<2)]
        inner=(grad @ V.T)*(1-h*h)
        return loss,[X.T @ inner+.08*W,inner.sum(0)+.08*b,h.T @ grad+.08*V,grad.sum(0),X.T @ grad+.08*S]
    W,b,V,c,S=optimize([rng.normal(0,.13,(p,8)),np.zeros(8),rng.normal(0,.12,(8,2)),
                       np.zeros(2),np.c_[ridge,np.zeros(p)]],objective,70)
    return dict(w,W=W,b=b,V=V,c=c,skip=S,ridge=ridge,
                constant_sd=float(y.std()*np.sqrt(wt @ (Y-X @ ridge)**2)))


def report(a,b):
    diff=a-b
    boots=np.random.default_rng(1703).choice(diff,(4000,len(a))).mean(1)
    return dict(delta=diff.mean(),ci95=np.quantile(boots,[.025,.975]),helped=int((diff<0).sum()))


def test_one(models,r,y):
    v15,w,plain=models
    pooled=oblique.pool(r)
    old=oblique.predict(v15,pooled)
    if old is None:
        return None
    pred=set17.predict(w,r,pooled)
    ablated=set17.predict(plain,r,pooled)
    if pred is None or ablated is None:
        return []
    mu,s=pred
    z=set17.inputs(set17.pool(r,*pooled[:2]),w).mean(0)-w['avg']
    ridge=w['mean']+w['sd']*(z @ w['ridge'])
    if not w['bounds'][0]<=ridge<=w['bounds'][1]:
        return []
    def nll(sd):
        return .5*((mu-y)/sd)**2+np.log(sd)+.5*np.log(2*np.pi)
    return [abs(mu-y),abs(old-y),abs(ridge-y),abs(ablated[0]-y),nll(s),nll(w['constant_sd'])]


def data():
    d=json.loads((ROOT/'rerun_studio/studio.json').read_text())
    rows=[np.array([f[k]['portrait'][:6] for f in r for k in ('full','crop') if f.get(k,{}).get('portrait')]) for r in d['rows']]
    full=[np.array([f['full']['portrait'][:6] for f in r if f.get('full',{}).get('portrait')]) for r in d['rows']]
    assert len(rows)==106 and sum(map(len,rows))==1858
    return rows,full,np.array(d['y'])


def main():
    rows,full,y=data()
    aux=auxiliary()
    scores={k:[] for k in ['full','rotation_sim','three_band_sim']}
    offered=dict.fromkeys(scores,0)
    retained=dict.fromkeys(scores,0)
    baseline=dict.fromkeys(scores,0)
    for fold in range(5):
        use=np.arange(len(y))%5!=fold
        trainrows=[rows[i] for i in np.flatnonzero(use)]
        models=train.fit(trainrows,y[use]),fit(trainrows,y[use],aux),fit(trainrows,y[use],{})
        for i in np.flatnonzero(~use):
            for name in scores:
                samples=[full[i]] if name=='full' else [v for _,v in train.trials(full[i],i,sparse=name=='three_band_sim')]
                trials=[test_one(models,v,y[i]) for v in samples]
                offered[name]+=len(trials)
                baseline[name]+=sum(t is not None for t in trials)
                ok=[t for t in trials if t]
                retained[name]+=len(ok)
                if ok:
                    scores[name].append(np.mean(ok,0))
        print('Finished fold',fold+1,flush=True)
    result={}
    for name,values in scores.items():
        a,b,c,d,l,k=np.array(values).T
        result[name]=dict(adults=len(a),offered=offered[name],v15_supported=baseline[name],common=retained[name],
             v17=a.mean(),v15=b.mean(),ridge=c.mean(),no_transfer=d.mean(),vs_v15=report(a,b),
             vs_ridge=report(a,c),nll=l.mean(),constant_nll=k.mean())
    save(ROOT/'rerun_studio/v17.json',result)
    save(HERE/'weights.json',fit(rows,y,aux))
    print((ROOT/'rerun_studio/v17.json').read_text())


if __name__=='__main__':
    main()
