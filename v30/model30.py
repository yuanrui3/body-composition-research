"""Body-only readout of v29's retained evidence. No demographic inputs."""
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v28"))
import model28 as v

ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'rerun_v30'
PATH=CACHE/'model.npz'
MODES=('baseline','muscle','calibration','combined')

def evaluate(h,coef,head,row,mode):
    if mode not in MODES:raise ValueError('Unsupported readout')
    p,w=v.predict(h,coef,row)
    if not np.isfinite(p) or v.m.tier(row[:,0]>0)!=0:return p,w
    x=v.m.features(h,row)
    raw=x @ h['beta']+h['bias']
    tail,muscle=x @ head['beta']+head['bias']
    shift=.7*(tail-raw) if mode in ('calibration','combined') else 0.
    if mode in ('muscle','combined'):
        intercept,slope,alone,both=head['adjust']
        residual=muscle-(intercept+slope*raw)
        shift+=np.clip(residual*(both if mode=='combined' else alone),-1.5,1.5)
    new=float(np.clip(p+np.clip(shift,-3.,3.),*h['bounds']))
    return new,w+abs(new-p)

def points(state,head,indices):
    row,_=v.pool(state.h,[state.views[i] for i in indices],[state.clips[i] for i in indices])
    return evaluate(state.h,state.coef,head,row,head['mode'])

def result(state,head,base):
    # Only combined points are offered. Upper-only ranges stay labelled v29.
    if 'pct' not in base or base.get('tier')!='combined' or base.get('model')!='v29':return None
    ids=range(len(state.views))
    p,w=points(state,head,ids)
    if not np.isfinite(p+w):return None
    out=dict(base,model='v30',pct=round(p,2),low=round(max(0,p-w),1),
             high=round(min(100,p+w),1),default=head['default'],variant=head['mode'])
    out.pop('recentSpan',None)
    if 'halfGap' in base:
        mid=len(ids)//2
        a,b=[points(state,head,ix)[0] for ix in (ids[:mid],ids[mid:])]
        out['halfGap']=round(abs(round(a,2)-round(b,2)),2)
        out['halfCheck']='unstable' if out['halfGap']>4 else 'checked'
    return out

def load(h,coef,path=PATH):
    with np.load(path,allow_pickle=False) as d:
        if (d['schema']!='v30.1' or d['field_validated'] or d['face_enabled']
            or not np.array_equal(d['parent'],h['beta']) or not np.array_equal(d['coef'],coef)
            or str(d['mode']) not in ('calibration','combined')):
            raise ValueError('Incompatible v30 head')
        head={key:d[key] for key in ('beta','bias','adjust')}
        for key,shape in zip(head,[(len(h['beta']),2),(2,),(4,)]):
            if head[key].shape!=shape or not np.isfinite(head[key]).all():raise ValueError('Invalid v30 weights')
        for flag in ('review','default'):
            if d[flag].shape!=() or d[flag].dtype!=bool:raise ValueError('Invalid v30 flags')
        if not d['review']:return None
        return dict(head,mode=str(d['mode']),default=bool(d['default']))
