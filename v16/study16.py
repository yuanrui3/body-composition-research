"""Local v16 participant-disjoint pilot. Export aggregate metrics only."""
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
import sys

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/v) for v in ('v15','v7','v6','v6/legacy5')]
import train
import geometry
import media
import evaluate
import workbook
import vein_learn
from vein_eval import metrics
import appearance


def fit_vessel(rows):
    x=np.vstack([a.reshape(-1,24) for _,a,_ in rows])
    y=np.concatenate([target.ravel() for _,_,target in rows]).astype(float)
    center,scale=x.mean(0),np.maximum(x.std(0),1e-8)
    z=np.c_[np.ones(len(y)),np.clip((x-center)/scale,-5,5)]
    weights=np.where(y>0,.5/y.sum(),.5/(len(y)-y.sum()))
    def objective(b):
        r=z @ b
        return (weights @ (np.logaddexp(0,r)-y*r)+.025*b[1:] @ b[1:],
                z.T @ (weights*(expit(r)-y))+.05*np.r_[0.,b[1:]])
    sol=minimize(objective,np.zeros(25),jac=True,method='L-BFGS-B')
    if not sol.success:
        raise RuntimeError(sol.message)
    return dict(schema=appearance.SCHEMA,field_validated=False,center=center,scale=scale,
                coef=sol.x[1:],bias=float(sol.x[0]))


def vessels():
    rows=[]
    for person,_,region,rgb,target in vein_learn.pairs(ROOT/'samples/hypervein'):
        if region!='arms':
            continue
        small=cv2.resize(rgb,None,fx=.125,fy=.125,interpolation=cv2.INTER_AREA)
        mask=cv2.resize(target.astype('float32'),None,fx=.125,fy=.125,interpolation=cv2.INTER_AREA)
        rows.append((person,appearance.vessel_map(small)[3:-3,3:-3],mask[3:-3,3:-3]>=.5))
    subjects=set(s for s,_,_ in rows)
    assert len(subjects)==2 and len(rows)==4
    scores=[]
    for subject in sorted(subjects):
        m=fit_vessel([r for r in rows if r[0]!=subject])
        for who,x,y in rows:
            if who==subject:
                scores.append(metrics(y,appearance.response(x,m)))
    model=fit_vessel(rows)
    return model,dict(people=2,images=4,**{k:float(np.mean([s[k] for s in scores])) for k in scores[0]})


def collect(source,model):
    data=json.loads((ROOT/'rerun_studio/studio.json').read_text())
    y=np.asarray(data['y'])
    cohort=evaluate.cohort(source)
    keys=sorted(cohort,key=lambda k:sha256(('paired3/'+k).encode()).digest())
    np.testing.assert_allclose(y,[cohort[k]['fat'] for k in keys],rtol=0,atol=1e-8)
    table=workbook.read(source/'Dataset_physical-fitness.xlsx')['Body composition']
    assert [table[0][c] for c in (25,26)]==['Left arm muscle mass (kg)','Right arm muscle mass (kg)']
    records=workbook.index(table)
    files=sorted((ROOT/'rerun_studio').glob('S*.png'))+sorted((ROOT/'rerun_examples/frames').glob('case-*.png'))
    assert len(files)==15
    pose=media.make_pose()
    details=[]
    seen=set()
    for j,path in enumerate(files):
        rgb=media.photo(path)
        detected=pose.infer(rgb)
        if pose.det.ambiguous:
            raise ValueError('Ambiguous studio control')
        detail=appearance.measure(rgb,detected,model)
        g=geometry.measure(rgb,pose)
        if g['portrait'] is None or g['contour'] is None:
            raise ValueError('Unexpected missing geometry')
        matches={i for i,r in enumerate(data['rows']) for f in r if 'full' in f and
                 all(f['full'][k]==g[k] for k in ('portrait','contour'))}
        if len(matches)!=1 or matches & seen:
            raise ValueError('Missing, duplicate or ambiguous pairing')
        i=matches.pop()
        assert j>=10 or i==j
        seen.add(i)
        if detail is None:
            continue
        arm=np.mean([float(records[keys[i]][c]) for c in (25,26)])
        details.append((i,np.array(g['portrait'][:6]),detail[0],detail[1],arm))
    others=[i for i in range(len(y)) if i not in seen]
    assert len(others)==91
    rows=[np.array([f[k]['portrait'][:6] for f in data['rows'][i] for k in ('full','crop')
                    if k in f and f[k]['portrait']]) for i in others]
    return train.fit(rows,y[others]),details,y


def ridge(x,target):
    center=x.mean(0)
    scale=np.maximum(x.std(0),1e-9)
    a=np.clip((x-center)/scale,-3,3)
    coef=np.linalg.solve(a.T @ a+len(a)*np.eye(a.shape[1]),a.T @ target)
    return dict(center=center,scale=scale,coef=coef,low=x.min(0),high=x.max(0))


def correction(x,target,hold):
    """Zero at training mean appearance. All preprocessing excludes hold."""
    fit=np.arange(len(x))!=hold
    m=ridge(x[fit],target[fit])
    return float(np.clip((x[hold]-m['center'])/m['scale'],-3,3) @ m['coef'])


def shadow_fit(details,y,shape):
    # Store only the pilot regression parameters. Do not export participant rows.
    fits={}
    for key,w in shape['fits'].items():
        features,targets=[],[]
        for i,g,x,_,_ in details:
            a=g[list(map(int,key))]
            if not np.all((a>=w['low'])&(a<=w['high'])):
                continue
            pred=float((a-w['center'])/w['scale'] @ w['coef']+shape['mean'])
            if shape['bounds'][0]<=pred<=shape['bounds'][1]:
                features.append(x)
                targets.append(y[i]-pred)
        if len(features)>=10:
            fits[key]=dict(shape=w,detail=ridge(np.array(features),np.array(targets)),n=len(features))
    return dict(schema='v16-shadow-1',apply_to_estimate=False,field_validated=False,
                mean=shape['mean'],bounds=shape['bounds'],fits=fits)


def summarize(base,estimate):
    diff=abs(estimate)-abs(base)
    draws=np.random.default_rng(1601).choice(diff,(4000,len(diff))).mean(1)
    return dict(n=len(diff),baseline_mae=float(np.mean(abs(base))),mae=float(np.mean(abs(estimate))),
                delta=float(diff.mean()),ci95=np.quantile(draws,[.025,.975]).tolist(),helped=int(sum(diff<0)))


def compare(details,y,m,subset=False,sparse=False):
    errors=[]
    for bands in combinations(range(6),3 if sparse else 6):
        k=''.join(map(str,bands))
        w=m['fits'][k]
        eligible=[]
        for i,g,x,_,_ in details:
            if subset and i>=10:
                continue
            a=g[list(bands)]
            if np.all((a>=w['low'])&(a<=w['high'])):
                p=float((a-w['center'])/w['scale'] @ w['coef']+m['mean'])
                if m['bounds'][0]<=p<=m['bounds'][1]:
                    eligible.append((i,p-y[i],x))
        if len(eligible)<5:
            continue
        ids,base,x=map(np.asarray,zip(*eligible))
        tests=[x[:,:8],x[:,8:],x]
        for j,i in enumerate(ids):
            errors.append((i,[base[j]]+[base[j]+correction(z,-base,j) for z in tests]))
    if not errors:
        raise ValueError('No supported controls')
    ids=sorted({i for i,_ in errors})
    ae=np.array([np.mean([np.abs(e) for j,e in errors if j==i],0) for i in ids])
    return dict(views=len(errors),**{name:summarize(ae[:,0],ae[:,j]) for j,name in enumerate(('shading','vessel','both'),1)})


def arm_test(details):
    x=np.array([r[2][:8] for r in details])
    y=np.array([r[4] for r in details])
    baseline=np.array([np.delete(y,i).mean() for i in range(len(x))])
    yhat=baseline+[correction(x,y-baseline[i],i) for i in range(len(x))]
    return summarize(baseline-y,yhat-y)


def range_check(details,y,shape):
    """Post hoc optical support check on one still per adult, before video pooling."""
    errors=[]
    for j,(i,g,x,_,_) in enumerate(details):
        w=shadow_fit(details[:j]+details[j+1:],y,shape)
        fit=w['fits']['012345']
        if not appearance.inside(g,fit['shape']) or not appearance.inside(x,fit['detail']):
            continue
        a=fit['shape']
        base=w['mean']+(g-a['center'])/a['scale'] @ a['coef']
        m=fit['detail']
        pred=base+np.clip((x-m['center'])/m['scale'],-3,3) @ m['coef']
        lo,hi=w['bounds']
        if lo<=base<=hi and lo<=pred<=hi:
            errors.append([base-y[i],pred-y[i]])
    return dict(eligible=len(errors),total=len(details),
                paired=summarize(*np.array(errors).T) if errors else None)


def main(source):
    cv2.setNumThreads(1)
    model,quality=vessels()
    m,details,y=collect(source,model)
    widths=[w for row in details for w in row[3]]
    result=dict(reference='Tanita MC-980 BIA',field_validated=False,train_shape=m['n'],
                paired_rgb=len(details),strips=len(widths),width_px=np.quantile(widths,[0,.5,1]).tolist(),
                vessel_localization=quality,arm_muscle_kg=arm_test(details),
                all_six=compare(details,y,m),first_ten=compare(details,y,m,subset=True),
                three_bands=compare(details,y,m,sparse=True),
                posthoc_still_range=range_check(details,y,m))
    appearance.SHADOW.write_text(json.dumps(shadow_fit(details,y,m),default=lambda x:x.tolist(),allow_nan=False,indent=2)+'\n')
    appearance.WEIGHTS.write_text(json.dumps(model,default=lambda x:x.tolist(),allow_nan=False,indent=2)+'\n')
    (ROOT/'rerun_studio/v16.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    for key,v in result.items():
        print(key,v.get('both',v) if isinstance(v,dict) else v)

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Downloads')
