"""Mask-aware, within-visit fusion. The v8 branch remains the fallback."""
import numpy as np
import regions
import fusion
import pooling
import sets
import uncertainty

PENALTY = .30
N = 6


def collect(rows):
    """Only actual geometry failures can donate. Never recycle a failed range check."""
    if any(set(r['reasons']) & {'multiple_people','duplicate_input'} for r in rows):
        raise ValueError('Ambiguous session')
    values = [r['partial'] for r in rows if r['portrait'] is None
              and regions.count(r['partial']) >= regions.MIN_BANDS]
    if not values:
        return np.empty((0,N))
    a = np.asarray(values,float)
    if a.shape != (len(values),N) or np.isinf(a).any() or (a<=0).any():
        raise ValueError('Invalid partial view')
    return a


def trim(partials, limits):
    """Filter coordinates using the complete-view ranges of the training adults."""
    low,high = [np.asarray(limits[k][:N],float) for k in ('low','high')]
    valid = np.isfinite(partials) & (partials >= low) & (partials <= high)
    ok = valid.sum(axis=1) >= regions.MIN_BANDS
    return np.where(valid,partials,np.nan)[ok]


def blend(base, extra, n):
    """One supplementary vote, even for bursts. Never impute an unobserved band."""
    if n<1 or len(base)<N or extra.ndim!=2 or extra.shape[1]!=N:
        raise ValueError('Invalid fusion input')
    updated = np.array(base, dtype=float, copy=True)
    mask = np.isfinite(extra).any(axis=0)
    for j in np.flatnonzero(mask):
        donor = np.nanmedian(extra[:,j])
        updated[j] += (donor-updated[j])/(n+1)
    return updated,mask


def train(records, target):
    """Learn the change to an inner held-out baseline. No intercept or person features."""
    if not records:
        raise ValueError('No eligible training sessions')
    ids = np.array([r['i'] for r in records])
    keys, inverse, sizes = np.unique(ids,return_inverse=True,return_counts=True)
    w = 1/(len(keys)*sizes[inverse])
    x = np.stack([r['change'] for r in records])
    y = target[ids]-np.array([r['baseline'] for r in records])
    coef = np.linalg.solve((x.T*w)@x + PENALTY*np.eye(N), (x.T*w)@y)
    if not np.isfinite(coef).all():
        raise ValueError('Invalid residual fit')
    return dict(n=len(keys),contributors=len(set(ids[np.any(x!=0,axis=1)].tolist())),
                penalty=PENALTY,coef=coef.tolist())


def joint(x, q, pose, scores, extra, model, correction, weights=None):
    """Return unrounded research outputs. Both pre- and post-adjustment bounds apply."""
    base = pooling.design(x,q,pose)
    diagnostics = sets.diagnostics(q,pose,scores)
    lo,hi = model['reference_range']

    def calibrated(z):
        raw = float(fusion.apply(model,z))
        if not sets.accepts(model,z,raw):
            return None
        pred = float(uncertainty.predict(correction,[raw],[diagnostics])[0][0])
        return pred if lo<=pred<=hi else None

    old = calibrated(base)
    if old is None:
        return None
    new,mask = blend(base,extra,len(q))
    change = (new[:N]-base[:N])/model['scale'][:N]
    fixed = calibrated(new)
    failed = fixed is None
    if failed:
        change[:] = 0.
        fixed = old
    learned = old if weights is None else old+float(change @ weights['coef'])
    if not lo<=learned<=hi:
        failed = True
        learned = old
    return dict(baseline=old,fixed=fixed,learned=learned,change=change,
                used=0 if failed else len(extra),available=len(extra),
                bands=int(mask.sum()),reverted=failed,anchors=len(q))


def one(x, estimate, extra, model):
    """Counterfactual only. Keep all other v7 features from the clearest view."""
    new, mask = blend(x[:sets.BASE],extra,1)
    pred = float(fusion.apply(model,new))
    ok = sets.accepts(model,new,pred)
    return dict(baseline=float(estimate),fixed=pred if ok and len(extra) else float(estimate),
                used=len(extra) if ok else 0, available=len(extra),bands=int(mask.sum()),
                reverted=not ok,anchors=1)
