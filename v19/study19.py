"""One vote per held-out participant. No test-fold crop or fit selection."""
from pathlib import Path
from hashlib import sha256
import sys
import json

import numpy as np

import extract
import stable
import study18


def load_bags(source):
    cohort = extract.acquire.evaluate.cohort(source)
    keys = sorted(cohort, key=lambda key:sha256(('paired3/'+key).encode()).digest())
    y = np.asarray([cohort[k]['fat'] for k in keys])
    female = np.asarray([cohort[k]['female']==1 for k in keys])
    data = json.loads((stable.ROOT/'rerun_studio/studio.json').read_text())
    np.testing.assert_allclose(y, data['y'], atol=1e-8, rtol=0)
    assert len(keys) == len(data['rows']) == 106
    sets = []
    for i,row in enumerate(data['rows']):
        with np.load(extract.CACHE / 'embeddings' / f'{i}.npz') as file:
            ids = list(file['ids'])
            assert len(set(ids)) == len(ids) <= 4
            assert all(row[t]['full']['portrait'] is not None for t in ids)
            # The existing archive writer has two slots named hi and lo.
            # Both now hold native 4K data, indexed by time and framing.
            a = np.stack([file[k].reshape(len(ids),3,1024) for k in ('hi','lo')])
            valid = np.isfinite(a).all(-1)
            assert np.isnan(a[~valid]).all()
            np.testing.assert_allclose(np.linalg.norm(a[valid],axis=1),1.,atol=1e-6)
            sets.append(a)
    return sets, y, female


def scores(a,weights,matched):
    # Select exactly the same real timestamps in each paired comparison.
    valid = np.isfinite(a).all(-1)
    if matched == 'original':
        use = valid[:,:,0].all(0)
        return np.array([stable.compare(w,b[use,0])[0] for w,b in zip(weights,a)],dtype=float)
    if matched == 'all':
        use = valid.all((0,2))
        valid = np.broadcast_to(use[None,:,None],valid.shape)
    return np.array([[stable.compare(weights[m],a[m,valid[m,:,j],j])[0]
                      for j in range(3)] for m in range(2)],dtype=float)


def evaluate(sets,y,refit=False):
    # Primary test freezes the original v18 readout for both branches.
    train_bags = [a[0,np.isfinite(a[0,:,0]).all(-1),0] for a in sets]
    assert sum(map(len,train_bags)) == 398
    usable = np.array([len(b)>=2 for b in train_bags])
    assert usable.sum()==100
    original = np.full((len(y),2),np.nan)
    matched = np.full((len(y),2,3),np.nan)
    separate = np.full_like(matched,np.nan)
    for fold in range(5):
        held = np.arange(len(y))%5==fold
        train = np.flatnonzero(~held & usable)
        w = study18.fit([train_bags[i] for i in train],y[train])
        weights = [w,w]
        if refit:
            # Secondary check for a shift in the training feature distribution.
            new = [a[1,np.isfinite(a[1,:,0]).all(-1),0] for a in sets]
            idx = np.flatnonzero(~held & np.array([len(b)>=2 for b in new]))
            weights[1] = study18.fit([new[i] for i in idx],y[idx])
        for i in np.flatnonzero(held):
            original[i] = scores(sets[i],weights,'original')
            matched[i] = scores(sets[i],weights,'all')
            separate[i] = scores(sets[i],weights,'independent')
    v18 = separate[:,0,0]
    assert np.isfinite(v18).sum()==99
    ref = json.loads((stable.ROOT/'v18/results.json').read_text())['primary_rgb']
    np.testing.assert_allclose(np.nanmean(abs(v18-y)),ref['v18'],atol=1e-6,rtol=0)
    return original,matched,separate


def paired(values):
    a,b = values.T
    return dict(n=len(a),v18=a.mean(),v19=b.mean(),v19_minus_v18=study18.report(b,a))


def summarize(y,original,matched,separate):
    valid = np.isfinite(original).all(1)
    same = np.isfinite(matched).all((1,2))
    accepted = np.isfinite(separate)
    ranges = np.ptp(matched[same],axis=2)
    return dict(offered=len(y), original_coverage_v18_v19=accepted[:,:,0].sum(0),
                three_framing_coverage_v18_v19=accepted.all(2).sum(0),
                original_mae=paired(abs(original[valid]-y[valid,None])),
                three_framing_range=paired(ranges),
                three_framing_mae=paired(abs(matched[same]-y[same,None,None]).mean(2)),
                range_p90_v18_v19=np.quantile(ranges,.90,axis=0))


if __name__ == '__main__':
    sets,y,female = load_bags(Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Downloads')
    for refit,name in [(False,'results.json'),(True,'refit_check.json')]:
        arrays = evaluate(sets,y,refit)
        results = {key:summarize(y[mask],*[a[mask] for a in arrays])
                   for key,mask in [('all',np.ones(len(y),bool)),('women',female),('men',~female)]}
        study18.save(extract.CACHE/name,results)
        print(name,json.dumps(results['all'],indent=2,default=lambda a:a.tolist()))
