"""Participant-disjoint partial torso regression and simulated projection controls."""
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v6'))
import oblique

def fit(rows,y):
    # Combine per-adult medians and individual frames with equal mass, then
    # give each adult one vote regardless of recording length.
    x = np.vstack([np.vstack([r,np.median(r,axis=0)]) for r in rows])
    w = np.concatenate([np.r_[np.full(len(r),.5/len(r)),.5] for r in rows])
    target = np.repeat(y-y.mean(),[len(r)+1 for r in rows])
    center = np.average(x,weights=w,axis=0)
    scale = np.sqrt(np.average((x-center)**2,weights=w,axis=0))
    z = (x-center)/scale
    fits = {}
    for size in range(3,7):
        for inds in combinations(range(6),size):
            idx=list(inds)
            a=z[:,idx]
            beta=np.linalg.solve((a.T*w) @ a+.08*w.sum()*np.eye(size),(a.T*w) @ target)
            fits[''.join(map(str,inds))] = dict(center=center[idx].tolist(),scale=scale[idx].tolist(),
                coef=beta.tolist(),low=x[:,idx].min(0).tolist(),high=x[:,idx].max(0).tolist())
    return dict(schema=oblique.SCHEMA,n=len(y),mean=float(y.mean()),bounds=[float(y.min()),float(y.max())],
                field_validated=False,fits=fits)


def trials(row,i,sparse=False):
    rng=np.random.default_rng([1501,i])
    for _ in range(32):
        idx=rng.choice(len(row),min(len(row),2 if sparse else 4),replace=False)
        depth=oblique.DEPTH+rng.uniform(-.10,.10)
        orig=row[idx]
        yaw=rng.uniform(20,45,len(idx))[:,None]
        def factor(angle,ratio):
            return np.sqrt(1+(ratio**2-1)*np.sin(np.deg2rad(angle))**2)
        raw=orig*factor(yaw,depth)+rng.normal(0,.012,orig.shape)
        corrected=raw/factor(yaw+rng.normal(0,6,yaw.shape),oblique.DEPTH)
        if sparse:
            hidden=rng.choice(6,3,replace=False)
            raw[:,hidden]=corrected[:,hidden]=np.nan
            yield raw,corrected
            continue
        for j in range(len(idx)):
            start=rng.integers(5)
            raw[j,start:start+2]=corrected[j,start:start+2]=np.nan
        yield raw,corrected


def main():
    data=json.loads((HERE.parent/'rerun_studio/studio.json').read_text())
    y=np.asarray(data['y'],float)
    rows=[np.array([f[k]['portrait'][:6] for f in r for k in ('full','crop')
                   if k in f and f[k]['portrait']]) for r in data['rows']]
    assert y.shape==(106,) and sum(map(len,rows))==1858 and np.isfinite(y).all()
    errors={name:[] for name in ('complete','masked_rotated','common_support','two_frames_three_bands')}
    for fold in range(5):
        train=np.arange(len(y))%5!=fold
        m=fit([r for r,ok in zip(rows,train) if ok],y[train])
        for i in np.flatnonzero(~train):
            tests={name:[] for name in errors}
            # Use one representation per timestamp in evaluation.
            r=np.array([f['full']['portrait'][:6] for f in data['rows'][i]
                        if 'full' in f and f['full']['portrait']])
            p=oblique.predict(m,oblique.pool(r))
            if p is not None:
                tests['complete'].append([p,m['mean']])
            for raw,adj in trials(r,i):
                a,b=[oblique.predict(m,oblique.pool(x)) for x in (raw,adj)]
                if b is not None:
                    tests['masked_rotated'].append([b,m['mean']])
                    if a is not None:
                        tests['common_support'].append([b,a])
            for _,adj in trials(r,i,sparse=True):
                p=oblique.predict(m,oblique.pool(adj))
                if p is not None:
                    tests['two_frames_three_bands'].append([p,m['mean']])
            for name,pairs in tests.items():
                if pairs:
                    errors[name].append((len(pairs),abs(np.array(pairs)-y[i]).mean(0)))
    result={}
    for name,tests in errors.items():
        e=np.array([x for _,x in tests])
        delta=e[:,0]-e[:,1]
        boot=np.random.default_rng(1502).choice(delta,(4000,len(delta))).mean(1)
        result[name]=dict(adults=len(e),trials=sum(n for n,_ in tests),mae=float(e[:,0].mean()),
            comparator_mae=float(e[:,1].mean()),delta_ci95=np.quantile(boot,[.025,.975]).tolist())
    print(json.dumps(result,indent=2))
    (HERE.parent/'rerun_studio/validation.json').write_text(json.dumps(result,indent=2)+'\n')
    oblique.WEIGHTS.write_text(json.dumps(fit(rows,y),indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    main()
