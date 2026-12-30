"""ARA is eligibility only."""
from study28 import np,v,m,CACHE,save,os


def ara(h):
    with np.load(m.CACHE/'ara.npz') as old,np.load(CACHE/'ara.npz') as extra:
        raw=old['x'].reshape(-1,*m.SHAPE)
        alt=extra['extra']
        assert len(raw)==len(alt)==598
        merged=np.stack([v.merge(h,x,y) for x,y in zip(raw,alt)])
        merged[old['ambiguous'].ravel()|extra['bad']]=0
    def classify(x):
        t=np.array([m.tier(row) for row in m.quality(h,x)>0])
        return np.where((t>=0)&h['allowed'][t],t+1,0).reshape(299,2)
    def table(a,b):
        return np.bincount(a*3+b,minlength=9).reshape(3,3)
    def summarize(z):
        a,b=z.T
        return dict(matrix=table(a,b),native=int((a>0).sum()),small=int((b>0).sum()),
            both=int(((a>0)&(b>0)).sum()),changed=int((a!=b).sum()),combined_both=int(((a==1)&(b==1)).sum()))
    a,b=map(classify,(raw,merged))
    assert summarize(a)['native']==94
    report=dict(labels=['withheld','combined','upper'],v27=summarize(a),v28=summarize(b),
        native_transition=table(a[:,0],b[:,0]),smaller_transition=table(a[:,1],b[:,1]))
    save('eligibility',report)
    print(report)


if __name__=='__main__':
    os.umask(0o077)
    ara(m.load())
