"""Nested residual correction and matched ablations. Outputs are aggregate only."""
import os,json
import model28 as v
from view28 import ROOT,CACHE,m,np
import study27 as s
from compare27 import paired_summary
from itertools import combinations
HERE=CACHE

def save(name,obj,folder=HERE):
    folder.mkdir(parents=True,exist_ok=True)
    (folder/(name+'.json')).write_text(json.dumps(obj,allow_nan=False,indent=2,default=lambda a:a.tolist())+'\n')

def metrics(p,y,f,base,band=None,mask=None):
    stats=s.metrics(p,y,f,base,band,mask)
    stats['men']=s.metrics(p,y,~f,base,band,mask)['women']
    return stats

def paired(a,b,y,f):
    ok=np.isfinite(a)&np.isfinite(b)
    out={}
    for k,g in [('all',ok),('lean',f&(y<20)),('women',f),('other',f&(y>=20)),('men',~f)]:
        ix=g&ok
        if ix.sum()>=10:out[k]=paired_summary(abs(a[ix]-y[ix]),abs(b[ix]-y[ix]))
    return out

def corrections(groups,y,folds,lean,fitted):
    # The held adult is excluded from every stage, including residual targets.
    z=np.full((6,len(y),4),np.nan)
    def collect(h,j,k):
        for i in np.flatnonzero(folds==j):
            row,t,_=m.evidence(h,groups[i][0])
            if t==0:
                p=m.readout(h,row)
                z[k,i]=[*v.design(h,row,p),y[i]-p]
    for j,k in combinations(range(5),2):
        ix=np.flatnonzero((folds!=j)&(folds!=k))
        h=m.fit([groups[i] for i in ix],y[ix],lean[ix])
        collect(h,j,k)
        collect(h,k,j)
    for j in range(5):collect(fitted[j][0],j,5)
    result=[]
    for k,rows in enumerate(z):
        ok=np.isfinite(rows).all(1)
        assert not (ok&(folds==k)).any()
        x=rows[ok,:3]
        w=np.where(lean[ok],4.,1.)
        result.append(.2*np.linalg.solve((x.T*w)@x+np.eye(3)*5,(x.T*w)@rows[ok,3]))
    return result

def run():
    groups,y,f=s.load()
    folds=np.arange(len(y))%5
    lean=f&(y<20)
    fits=s.crossfit(groups,y,folds,lean)
    coefs=corrections(groups,y,folds,lean,fits)
    np.testing.assert_allclose(fits[5][0]['beta'],m.load()['beta'])
    scores={};bands={};both=0;rescues=0
    def record(name,p,w):
        for target,val in [(scores,p),(bands,w)]:
            target.setdefault(name,np.full(len(y),np.nan))[i]=val
    for i,g in enumerate(groups):
        k=folds[i]
        h=fits[k][0]
        zero=np.zeros(3)
        coef=coefs[k]
        with np.load(CACHE/'studio'/f'{i}.npz') as d,np.load(m.CACHE/'studio'/f'{i}.npz') as orig:
            np.testing.assert_array_equal(d['ids'],orig['ids'])
            extra=(d['extra'],d['crop_extra'])
        def evaluate(x,mode='all',adj=coef,clips=None):
            row,used=v.pool(h,x,[0]*len(x) if clips is None else clips,mode)
            return (*v.predict(h,adj,row),len(used))
        a=g[0]
        clips=[0]*(len(a)-1)+[1]
        for mode in ('quality','dedup','median','all'):
            record(mode,*evaluate(a,mode,zero)[:2])
        for mode in ('balanced','all'):
            record(mode+'_clips',*evaluate(a,mode,zero,clips)[:2])
        record('correction',*evaluate(a,'quality')[:2])
        for ix,tag in [(2,'waist'),(3,'hips'),(4,'thighs')]:
            b=a.copy();b[:,np.arange(5)!=ix]=0
            record(tag,*evaluate(b)[:2])
        for key,raw in s.cases(g).items():
            second=s.cases(extra)[key]
            x=np.stack([v.merge(h,l,r) for l,r in zip(raw,second)])
            record('v27_'+key,*evaluate(raw,'quality',zero)[:2])
            p,w,n=evaluate(x)
            record(key,p,w)
            if key=='complement' and np.isfinite(p):
                both+=int(n==2)
                rescues+=int(not np.isfinite(evaluate(x[:1])[0]))
            if key!='full':continue
            record('scale',*evaluate(x,'quality',zero)[:2])
            record('v28_clips',*evaluate(x,clips=clips)[:2])
            if len(a)==4:
                for label,views,mode,c in [('v27',a,'quality',zero),('v28',x,'all',coef)]:
                    gaps=[abs(evaluate(views[j],mode,c)[0]-evaluate(views[l],mode,c)[0]) for j,l in s.prev.PAIRS]
                    record(label+'_gap',np.mean(gaps),0)
                order=[3,2,1,0]
                np.testing.assert_allclose(evaluate(x[order],clips=clips[::-1])[0],evaluate(x,clips=clips)[0])
                np.testing.assert_allclose(evaluate(x[[0]*8+[1,2,3]],clips=[0]*10+[1])[0],evaluate(x,clips=clips)[0])
    with np.load(m.CACHE/'oof.npz') as d:
        np.testing.assert_allclose(scores['quality'],d['full'],atol=1e-6)
        base=d['base']
    a,b=scores['quality'],scores['full']
    tests={k:metrics(p,y,f,base,bands[k]) for k,p in scores.items() if not k.endswith('_gap')}
    differences={k:paired(a,scores[k],y,f) for k in ('scale','correction','balanced_clips','median','dedup','all','all_clips','full','v28_clips')}
    for k in ('upper','lower','portrait','complement','single','disjoint'):
        old,new=scores['v27_'+k],scores[k]
        differences[k]=paired(old,new,y,f)
        tests[k+'_added']=metrics(new,y,f,base,bands[k],~np.isfinite(old))
    gap=[scores[k+'_gap'] for k in ('v27','v28')]
    ok=np.isfinite(gap).all(0)
    result=dict(tests=tests,paired=differences,complement_both=both,complement_rescued=rescues,
        paired_gap=dict(v27=gap[0][ok].mean(),v28=gap[1][ok].mean(),paired=paired_summary(*[p[ok] for p in gap])))
    result['prediction_groups']={k:{vname:metrics(p,y,f,base,mask=mask)['all'] for vname,p in [('v27',a),('v28',b)]}
            for k,mask in [('below20',a<20),('20to25',(a>=20)&(a<25)),('25plus',a>=25)]}
    v24,v26=np.load(CACHE/'references.npy').T
    same=np.isfinite([a,b,v24,v26]).all(0)
    result['matched960']={name:metrics(p,y,f,base,mask=same) for name,p in zip(('v24','v26','v27','v28'),(v24,v26,a,b))}
    enabled=bool(np.isfinite(b).sum()>=np.isfinite(a).sum() and tests['full']['all']['in_band']>=.8 and
        differences['full']['all']['change']<=.20 and differences['full']['lean']['change']<=.25)
    result['review_enabled']=enabled
    np.savez(v.PATH,schema='v28.1',field_validated=False,parent=m.load()['beta'],coef=coefs[-1],enabled=enabled)
    np.savez(CACHE/'oof.npz',**scores)
    save('studio_results',result)
    print(enabled,tests['full'],result['paired_gap'])

if __name__=='__main__':
    os.umask(0o077)
    run()
