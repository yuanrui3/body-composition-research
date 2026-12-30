"""Fit an attention readout of frozen embeddings, benchmarked on identical views."""
from pathlib import Path
import json,sys
import numpy as np
from scipy.special import softmax
import rgb18
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'v17'))
from study17 import train,oblique,report,save,optimize,data,auxiliary,fit as fit17,set17


def fit(bags,y):
    # Fit PCA on equally weighted participant centroids, all training only.
    centroids=np.stack([a.mean(0) for a in bags])
    center=centroids.mean(0)
    direction=center/np.linalg.norm(center)
    _,s,v=np.linalg.svd(centroids-center,full_matrices=False)
    proj=v[:24].T/np.maximum(s[:24]/np.sqrt(len(y)),1e-6)
    z=np.zeros((len(y),4,24))
    valid=np.zeros(z.shape[:2],bool)
    for i,a in enumerate(bags):
        z[i,:len(a)]=(a-center) @ proj
        valid[i,:len(a)]=True
    x=(centroids-center) @ proj
    target=(y-y.mean())/y.std()
    ridge=np.linalg.solve(x.T @ x+.8*len(y)*np.eye(x.shape[1]),x.T @ target)
    def objective(q,b,c):
        p=softmax(np.where(valid,z @ q,-np.inf),axis=1)
        h=(p[:,:,None]*z).sum(1)
        error=(h @ b+c-target)/len(y)
        dq=np.einsum('ij,ijk->k',p*error[:,None]*((z-h[:,None]) @ b),z)
        loss=.5*len(y)*(error @ error)+.4*(b @ b+q @ q)
        return loss,[dq+.8*q,h.T @ error+.8*b,np.array([error.sum()])]
    q,b,c=optimize([np.zeros(24),ridge,np.zeros(1)],objective,80)
    return dict(schema='v18-rgb-1',field_validated=False,center=center,proj=proj,direction=direction,
                min_sim=float((centroids @ direction).min()),mean=y.mean(),sd=y.std(),
                bounds=[y.min(),y.max()],query=q,beta=b,bias=float(c[0]),ridge=ridge)


def load_bags():
    source=json.loads((ROOT/'rerun_studio/studio.json').read_text())['rows']
    out=[]
    for i,row in enumerate(source):
        with np.load(ROOT/f'rerun_v18/embeddings/{i}.npz') as d:
            ids=list(d['ids'])
            a,b=d['hi'],d['lo']
        if ids:
            assert len(set(ids))==len(ids)<=4 and a.shape==b.shape==(len(ids),1024)
            assert np.isfinite(a).all() and np.isfinite(b).all()
        out.append((np.array([row[t]['full']['portrait'][:6] for t in ids]),a,b))
    return out


def main():
    rows,_,y=data()
    bags=load_bags()
    transfer=auxiliary()
    valid=np.array([len(a)>=2 for _,a,b in bags])
    def model(mask):
        return fit([bags[i][1] for i in np.flatnonzero(mask&valid)],y[mask&valid])
    scores=[]
    supported=np.zeros(4,int)
    all_rgb=[]
    direct=[]
    for fold in range(5):
        use=np.arange(len(y))%5!=fold
        w=model(use)
        shape=train.fit([rows[i] for i in np.flatnonzero(use)],y[use])
        model17=fit17([rows[i] for i in np.flatnonzero(use)],y[use],transfer)
        for i in np.flatnonzero(~use&valid):
            g,a,b=bags[i]
            old=oblique.predict(shape,oblique.pool(g))
            hi=rgb18.predict(w,a)
            lo=rgb18.predict(w,b)
            probe=w['mean']+w['sd']*((a.mean(0)-w['center']) @ w['proj'] @ w['ridge'])
            if not w['bounds'][0]<=probe<=w['bounds'][1]:
                probe=None
            supported+=[v is not None for v in (old,hi,lo,probe)]
            if hi is not None and probe is not None:
                all_rgb.append([hi,probe,y[i]])
            if None not in (old,hi,lo,probe):
                scores.append([old,hi,lo,probe,.5*(old+hi),y[i]])
                estimate17=set17.predict(model17,g,oblique.pool(g))
                if estimate17 is not None:
                    direct.append([old,estimate17[0],hi,lo,y[i]])
    rgb,linear,ref=np.array(all_rgb).T
    shape,hi,lo,probe,blend,truth=np.array(scores).T
    err=lambda a:abs(a-truth)
    res=dict(available=int(valid.sum()),selected_frames=sum(len(a) for _,a,b in bags),offered=len(y),
             supported=dict(zip(('v15','v18','low_res','ridge'),supported.tolist())),
             primary_rgb=dict(n=len(ref),v18=abs(rgb-ref).mean(),ridge=abs(linear-ref).mean(),
                              vs_ridge=report(abs(rgb-ref),abs(linear-ref))),
             common=dict(n=len(truth),v15=err(shape).mean(),v18=err(hi).mean(),low_res=err(lo).mean(),
                         ridge=err(probe).mean(),equal_blend=err(blend).mean(),
                         vs_shape=report(err(hi),err(shape)),low_vs_shape=report(err(lo),err(shape)),
                         blend_vs_shape=report(err(blend),err(shape)),resolution_shift=abs(hi-lo).mean()))
    old,geom,high,low,reference=np.array(direct).T
    res['same_frames']=dict(adults=len(old),v15=abs(old-reference).mean(),
        v17=abs(geom-reference).mean(),v18_4k=abs(high-reference).mean(),
        v18_low=abs(low-reference).mean(),v18_vs_v17=report(abs(high-reference),abs(geom-reference)))
    save(rgb18.WEIGHTS,model(np.ones(len(y),bool)))
    save(ROOT/'rerun_v18/results.json',res)
    print((ROOT/'rerun_v18/results.json').read_text())


if __name__=='__main__':
    main()
