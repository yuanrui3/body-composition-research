"""Audit early exits against continued selection on the exact same recording."""
import json
from study29 import PRIVATE,HERE,MODES,s,np,os,save

def main():
    _,y,_=s.load()
    report=json.loads((HERE/'results.json').read_text())
    with np.load(PRIVATE/'oof.npz') as d:
        scores,reasons=d['results'],d['reasons']
    assert scores.shape==(2,106,len(MODES),3)
    out={}
    for mode,a,why in zip(('playback','spread'),scores,reasons):
        baseline=a[:,1]
        complete,stopped=a[:,-2],a[:,-1]
        assert baseline[:,1].sum()==952 and np.all(stopped[:,1]<=baseline[:,1])
        assert np.all(stopped[:,2]<=stopped[:,1])
        stats=report[mode]['groups']['all']
        for name,rows in zip(MODES,a.transpose(1,0,2)):
            assert np.isfinite(rows[:,0]).sum()==stats[name]['n']
            np.testing.assert_allclose(np.nanmean(abs(rows[:,0]-y)),stats[name]['mae'])
        early=stopped[:,1]<complete[:,1]
        assert not np.any(early&(why=='end'))
        np.testing.assert_allclose(stopped[~early],complete[~early],equal_nan=True)
        valid=early&np.isfinite(complete[:,0])&np.isfinite(stopped[:,0])
        info=dict(early=int(early.sum()),paired=int(valid.sum()),saved=int((complete[:,1]-stopped[:,1]).sum()))
        if valid.sum()>=5:
            before=stopped[valid,0]
            after=complete[valid,0]
            shift=abs(before-after)
            info.update(mean_shift=shift.mean(),p90_shift=np.quantile(shift,.9),over_one=int((shift>1).sum()),
                        mae_stopped=abs(before-y[valid]).mean(),mae_continued=abs(after-y[valid]).mean())
        out[mode]=info
    save('early_exit',out,HERE)
    print(out)

if __name__=='__main__':
    os.umask(0o077)
    main()
