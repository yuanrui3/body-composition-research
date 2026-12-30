"""V28 regional model. One observation per frame, one weight per distinct clip."""
from view28 import m,reg,CACHE,np
PATH=CACHE/'model.npz'

def merge(h,a,b):
    x=np.stack((a,b))
    return m.pool(x,m.quality(h,x))[0]

def median(x):
    # Smoothed geometric median. Two observations have their midpoint as solution.
    z=x.mean(0)
    for _ in range(8):
        w=1/np.maximum(1e-5,np.linalg.norm(x-z,axis=1))
        z=np.average(x,axis=0,weights=w)
    return z

def pool(h,views,clips,mode='all'):
    if len(views)!=len(clips):raise ValueError('Missing clip')
    out=np.zeros(m.SHAPE)
    used=set()
    if not len(views):return out,used
    x=np.asarray(views,float)
    q=m.quality(h,x)
    for r in range(len(out)):
        ranked=sorted(np.flatnonzero(q[:,r]),key=lambda i:(-q[i,r],x[i,r].tobytes(),clips[i]))
        if not ranked:continue
        keep=[]
        unit=[]
        for i in ranked:
            if mode in ('all','dedup'):
                vec=x[i,r,1+m.G:]
                vec=vec/max(1e-9,np.linalg.norm(vec))
                if any(u @ vec>=.997 for u in unit):continue
                unit.append(vec)
            keep.append(i)
        out[r,0]=q[keep[0],r]
        groups=sorted({clips[i] for i in keep}) if mode in ('all','balanced') else [None]
        centers=[]
        for c in groups:
            ix=[i for i in keep if c is None or clips[i]==c]
            if mode in ('all','median'):
                z=median(x[ix,r,1:])
            else:
                ix=[i for i in ix if q[i,r]>=q[ix[min(len(ix),4)-1],r]]
                z=np.average(x[ix,r,1:],axis=0,weights=q[ix,r]**2)
            used.update(ix)
            centers.append(z)
        out[r,1:]=median(np.stack(centers)) if mode=='all' else np.mean(centers,0)
    return out,used

def design(h,row,p):
    waist=(row[2,1]-h['geom'][2,0])/h['std'][2,0] if row[2,0] else 0.
    return np.array([1,(p-25)/10,np.clip(waist,-3,3)])

def predict(h,coef,row):
    p=m.readout(h,row)
    d=float(np.clip(design(h,row,p)@coef,-2,2))
    t=m.tier(row[:,0]>0)
    if t<0 or not h['allowed'][t]:return np.nan,np.nan
    if not all(h['bounds'][0]<=v<=h['bounds'][1] for v in (p,p+d)):return np.nan,np.nan
    return p+d,h['width'][t]+abs(d)

def decide(h,coef,views,clips):
    row,used=pool(h,views,clips)
    names=[name for name,r in zip(reg.NAMES,row) if r[0]]
    t=m.tier(row[:,0]>0)
    out=dict(status='regions',fieldValidated=False,used=len(used),clips=len({clips[i] for i in used}),
             regions=len(names),areas=names)
    if t<0:return out
    out['tier']=m.TIERS[t]
    if not h['allowed'][t]:return dict(out,status='calibration')
    p,w=predict(h,coef,row)
    if not np.isfinite(p):return dict(out,status='range')
    out.update(status='supported',model='v28',low=round(max(0,p-w),1),high=round(min(100,p+w),1))
    if t==0:out['pct']=round(float(p),2)
    return out

def load(h,path=PATH):
    with np.load(path,allow_pickle=False) as a:
        if (a['schema']!='v28.1' or a['field_validated'] or not np.array_equal(a['parent'],h['beta'])
                or a['coef'].shape!=(3,) or not np.isfinite(a['coef']).all()):raise ValueError('Invalid v28 model')
        return a['coef'] if a['enabled'] else None
