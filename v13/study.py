"""Compare a pose-normalized 3D trunk model against the frozen v10 procedure."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from . import evaluation as ev, observations as obs, shape, girth

OUT=Path(__file__).resolve().parent/'results'
MODES=('canonical','binned','raw','snap')
REFERENCE='Tanita MC-980 BIA'


def triangles_volume(vertices,faces):
    a,b,c=vertices[faces].transpose(1,0,2)
    return float(np.sum(a*np.cross(b,c))/6)


def holdout(views):
    """Completely omit the last near-side view during both reconstructions."""
    side=[i for i,v in enumerate(views) if v.bin=='side']
    if len(side)<2:
        return None
    i=side[-1]
    held=views[i]
    donors=views[:i]+views[i+1:]
    main=shape.reconstruct(donors)
    binned=shape.reconstruct(donors,'binned')
    if main is None or binned is None:
        return None
    preds=dict(canonical=shape.project(main,held),binned=shape.project(binned,held),
               side_bin=binned[:,1])
    return {name:100*abs(p-held.width) for name,p in preds.items()},held.resolved


def projection_report(records,sex):
    scores={}
    for strict in (False,True):
        errors={}
        for i,row in enumerate(records):
            if row is None:
                continue
            widths,resolved=row
            use=np.isfinite(widths['canonical'])
            if strict:
                use &= resolved
            if use.sum()>=3:
                errors[i]={k:float(d[use].mean()) for k,d in widths.items()}
        groups={}
        for name,g in ev.stats.GROUPS:
            ids=[i for i in errors if g is None or sex[i]==g]
            entry=groups[name]={'n':len(ids)}
            if len(ids)>=15:
                e={k:np.array([errors[i][k] for i in ids]) for k in ('canonical','binned','side_bin')}
                entry['mae']={k:float(d.mean()) for k,d in e.items()}
                entry['canonical_minus_binned']=ev.stats.change(e['canonical']-e['binned'])
        scores['resolved_only' if strict else 'all_observed']=groups
    return scores


def geometry(data,sex):
    n=len(data)
    shapes={k:np.full((n,len(shape.LEVELS),2),np.nan) for k in MODES}
    shapes['front']=np.full((n,len(shape.LEVELS)),np.nan)
    inputs={k:np.full((n,len(shape.FEATURES)),np.nan) for k in MODES}
    direct=[]
    counts=Counter()
    withheld=[]
    errors=[]
    for i,row in enumerate(data):
        frames=row['frames']
        direct.append(np.median([r['profile'] for r in frames if r.get('view')=='side'],axis=0))
        views=[]
        for frame in frames:
            v=shape.view(frame)
            if v is None:
                counts[frame.get('reason','orientation_or_outline')]+=1
            else:
                counts['accepted']+=1
                views.append(v)
        withheld.append(holdout(views))
        front=shape.frontal(views)
        if front is not None:
            shapes['front'][i]=front
        for method in MODES:
            d=shape.reconstruct(views,method)
            if d is None:
                continue
            shapes[method][i]=d
            inputs[method][i]=shape.features(d)
            if method=='canonical':
                vertices,faces=shape.mesh(d)
                errors.append(abs(triangles_volume(vertices,faces)/shape.volume(d)-1))
    if errors and max(errors)>.002:
        raise ValueError('Unexpected triangulated volume')
    inputs.update(v12_side=np.asarray(direct),front=shapes['front'])
    check=dict(frames=dict(counts),mesh_count=len(errors),max_relative_mesh_error=max(errors,default=None),
               projection_units='percent of projected torso length',
               held_side=projection_report(withheld,sex))
    if len(errors)>=40:
        check['median_diameters']=np.nanmedian(shapes['canonical'],axis=0).tolist()
    return inputs,shapes,check


def verify_v12(report):
    old=json.loads((obs.ROOT/'v12/results/study.json').read_text())['v10']
    for group in ('women','men','all'):
        for a,b in [('all_supported','all_supported'),('shape_used','side_used')]:
            prev=old[b][group]
            now=report['variants']['v12_side'][a][group]
            if (prev['n']!=now['n'] or any(abs(prev['scores']['front_side'][k]-v)>1e-9
                                             for k,v in now['scores']['v13'].items())):
                raise ValueError('Earlier side-view correction failed to reproduce')


def comparisons(base,inputs):
    """Compare added information directly on adults where both corrections apply."""
    pred={k:{} for k in inputs}
    for (test,bounds),train in zip(base.held,base.inner,strict=True):
        for name,x in inputs.items():
            m,_=ev._fit(train,base.y,x,bounds,name,base.digest)
            for i,b in test.items():
                p,reason=ev._score(m,x[i],b)
                if reason is None:
                    pred[name][i]=p
    result={}
    for k,q in pred.items():
        if k=='canonical':
            continue
        groups=result['canonical_minus_'+k]={}
        for name,g in ev.stats.GROUPS:
            ids=[i for i in sorted(q.keys()&pred['canonical'].keys()) if g is None or base.sex[i]==g]
            row=groups[name]=dict(n=len(ids))
            if len(ids)>=15:
                loss={z:abs(np.array([pred[z][i] for i in ids])-base.y[ids]) for z in (k,'canonical')}
                row['mae']={z:float(v.mean()) for z,v in loss.items()}
                row['change']=ev.stats.change(loss['canonical']-loss[k])
    return result


def write(path,x):
    path.write_text(json.dumps(x,indent=2,allow_nan=False,default=obs.acquire12.scalar)+'\n')


def run(data,source,out=OUT):
    obs.validate(data)
    y,sex=ev.trial10.labels(source)
    inputs,shapes,check=geometry(data,sex)
    print('Supported 3D reconstructions',check['mesh_count'],flush=True)
    check['measurements']=girth.evaluate(source,y,sex,shapes)
    base=ev.prepare([r['strong'] for r in data],y,sex)
    report,models=ev.evaluate_cached(base,inputs)
    verify_v12(report)
    out.mkdir(parents=True,exist_ok=True)
    artifact=dict(schema=ev.SCHEMA,reference=REFERENCE,features=list(shape.FEATURES),
                  levels=shape.LEVELS.tolist(),research_only=True,field_validated=False,
                  correction=models['canonical'])
    write(out/'weights.json',artifact)
    write(out/'geometry.json',check)
    report.update(reference=REFERENCE,field_validated=False,v12_reproduced=True,
                  primary='variants/canonical/all_supported/women/change',adults=len(y),
                  common_corrections=comparisons(base,inputs),
                  weights_sha256=sha256((out/'weights.json').read_bytes()).hexdigest())
    write(out/'study.json',report)
    print('Confirmed v10 and v12. Saved held-out comparisons and shape diagnostics.',flush=True)


if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--cache',type=Path)
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--out',type=Path,default=OUT)
    a=p.parse_args()
    rows=json.loads(a.cache.read_text()) if a.cache else obs.collect(a.source,a.jobs)
    run(rows,a.source,a.out)
