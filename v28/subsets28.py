"""Average over all combinations of the four original study views within each adult."""
from itertools import combinations
from study28 import np,s,v,m,CACHE,corrections,os,save,paired_summary

def main():
    groups,y,f=s.load()
    folds=np.arange(len(y))%5
    lean=f&(y<20)
    fits=s.crossfit(groups,y,folds,lean)
    coefs=corrections(groups,y,folds,lean,fits)
    with np.load(CACHE/'oof.npz') as stored:ref=stored['full']
    errors=np.full((len(y),4),np.nan)
    offered=0
    for i,(full,_) in enumerate(groups):
        if len(full)!=4:continue
        offered+=1
        k=folds[i]
        h=fits[k][0]
        with np.load(CACHE/'studio'/f'{i}.npz') as d:
            x=[v.merge(h,a,b) for a,b in zip(full,d['extra'])]
        for size in range(1,5):
            es=[]
            for subset in combinations(x,size):
                row,_=v.pool(h,subset,[0]*size)
                p,_=v.predict(h,coefs[k],row)
                if size==4:np.testing.assert_allclose(p,ref[i],atol=1e-6)
                es.append(abs(p-y[i]) if m.tier(row[:,0]>0)==0 else np.nan)
            errors[i,size-1]=np.mean(es)
    same=np.isfinite(errors).all(1)
    a=errors[same]
    out=dict(offered=offered,complete=len(a),mae=a.mean(0),
             four_minus_one=paired_summary(a[:,0],a[:,-1]),
             four_minus_two=paired_summary(a[:,1],a[:,-1]))
    save('subset_results',out)
    print(out)

if __name__=='__main__':
    os.umask(0o077)
    main()
