"""Compare equal photo budgets on whole-person folds, using actual observed profiles."""
import numpy as np

DRAWS = 32
ALPHA = .03
REPS = 4000
GROUPS = (('all', None), ('women', 1), ('men', 0))
PAIR_TESTS = [('front_side', k) for k in ('two_front', 'one_front', 'two_front_concat', 'side')]
POOL_TESTS = [('front_side', k) for k in ('front', 'side')] + [('ellipse', 'front')]


def profiles(frames, anatomical=False):
    front = [r['torso'] for r in frames if 'torso' in r] if anatomical else [
        r['widths'] for r in frames if r['view'] == 'front']
    side = [r['widths'] for r in frames if r['view'] == 'side']
    views = []
    for a in (front, side):
        x = np.asarray(a, float)
        if x.size and (x.shape != (len(a), 6) or not np.isfinite(x).all() or x.min() <= 0):
            raise ValueError('Invalid view')
        views.append(x.reshape(len(a), 6))
    return tuple(views)


def sample(front, side, i, first=False):
    if len(front) < 2 or not len(side):
        raise ValueError('Expected two front frames and a side')
    if first:
        a, b, s = front[:1], front[1:2], side[:1]
    else:
        rng = np.random.default_rng([12017, int(i)])
        ix = rng.integers(len(front), size=DRAWS)
        iy = rng.integers(len(front)-1, size=DRAWS)
        a, b = front[ix], front[iy + (iy >= ix)]
        s = side[rng.integers(len(side), size=DRAWS)]
    return dict(one_front=a, side=s, two_front=(a+b)/2, two_front_concat=np.c_[a, b],
                front_side=np.c_[a, s])


def pooled(front, side):
    if not len(front) or not len(side):
        raise ValueError('Both orientations are required')
    a, b = [np.median(x, axis=0, keepdims=True) for x in (front, side)]
    return dict(front=a, side=b, front_side=np.c_[a, b], ellipse=np.pi*a*b/4)


def stack(rows):
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def fit(x, y):
    """One standardized regression. Every adult must have an equal number of draws."""
    n, repeats, d = x.shape
    if (y.shape != (n,) or not np.isfinite(x).all() or not np.isfinite(y).all()
            or min(n, repeats, d) == 0 or np.any((y <= 0) | (y >= 100))):
        raise ValueError('Invalid training set')
    u = x.reshape(-1, d)
    center, scale = u.mean(0), u.std(0)
    scale[scale < 1e-10] = 1.
    z = (u-center)/scale
    coef = np.linalg.solve(z.T@z + ALPHA*len(u)*np.eye(d), z.T @ np.repeat(y-y.mean(), repeats))
    return dict(adults=n, draws=repeats, center=center.tolist(), scale=scale.tolist(),
                coef=coef.tolist(), intercept=float(y.mean()), low=u.min(0).tolist(),
                high=u.max(0).tolist(), bounds=[float(y.min()), float(y.max())])


def apply(m, x):
    x = np.asarray(x, float)
    if x.shape[-1] != len(m['coef']) or not np.isfinite(x).all():
        raise ValueError('Invalid profile length or value')
    p = (x-m['center'])/m['scale']@m['coef'] + m['intercept']
    valid = ((x >= m['low']) & (x <= m['high'])).all(-1)
    lo, hi = m['bounds']
    return p, valid & (p >= lo) & (p <= hi)


def cv(x, y, folds):
    if folds.shape != (len(x),) or set(folds) != set(range(5)):
        raise ValueError('Need all five person folds')
    p = np.zeros(x.shape[:2])
    ok = np.zeros_like(p, dtype=bool)
    for j in range(5):
        hold = folds == j
        p[hold], ok[hold] = apply(fit(x[~hold], y[~hold]), x[hold])
    return p, ok


def change(diff):
    pick = np.random.default_rng(12001).choice(diff, (REPS,len(diff))).mean(1)
    return dict(mean=float(diff.mean()), ci95=np.quantile(pick,[.025,.975]).tolist(),
                helped=int((diff < -1e-9).sum()), hurt=int((diff > 1e-9).sum()),
                tied=int((abs(diff) <= 1e-9).sum()))


def summarize(errors, sex, tests, use=None):
    """Average over draws inside each person before resampling people."""
    if use is None:
        use = np.ones_like(next(iter(errors.values())), dtype=bool)
    used = use.any(1)
    out = {}
    for name, value in GROUPS:
        sel = used if value is None else used & (sex == value)
        row = out[name] = dict(n=int(sel.sum()), draws=int(use[sel].sum()))
        if sel.sum() < 15:
            continue
        def mean(a):
            return np.where(use[sel], a[sel], 0).sum(1)/use[sel].sum(1)
        ae = {k: mean(abs(e)) for k,e in errors.items()}
        row['scores'] = {k: dict(mae=float(ae[k].mean()), bias=float(mean(e).mean()),
                                 rmse=float(np.sqrt(mean(e**2).mean()))) for k,e in errors.items()}
        row['change'] = {a+'_minus_'+b: change(ae[a]-ae[b]) for a,b in tests}
    return out


def benchmark(designs, y, sex, folds, tests):
    errs, supported = {}, {}
    for k, x in designs.items():
        p, supported[k] = cv(x, y, folds)
        errs[k] = p-y[:,None]
    a,b = tests[0]
    shared = supported[a] & supported[b]
    return dict(untrimmed=summarize(errs, sex, tests),
                common_support=summarize({a: errs[a], b: errs[b]}, sex, [(a,b)], shared),
                support={k: dict(adults=int(q.any(1).sum()), draws=int(q.sum()))
                         for k,q in supported.items()})


def refit_interval(designs, y, folds, reps=1000):
    """Bootstrap adults, repeating all draws of each sampled adult inside its fixed fold."""
    rng = np.random.default_rng(12383)
    values = []
    while len(values) < reps:
        ids = rng.integers(len(y), size=len(y))
        f = folds[ids]
        if len(set(f)) != 5:
            continue
        er = [np.abs(cv(designs[k][ids],y[ids],f)[0]-y[ids,None]).mean()
              for k in ('front_side','two_front')]
        values.append(er[0]-er[1])
    return dict(refits=reps, ci95=np.quantile(values,[.025,.975]).tolist())


def reserved(views, sex):
    """Predict a separate final side observation, in percent of apparent full height."""
    from v6.legacy5.core import oof
    ids = np.array([i for i,(f,s) in enumerate(views) if len(f)>=2 and len(s)>=2])
    if len(ids)<40:
        return {'n':len(ids)}
    x = stack([sample(*views[i],i,first=True) for i in ids])
    target = np.stack([views[i][1][-1] for i in ids])
    p = {k:oof(x[k][:,0], target, ids%5, alpha=ALPHA)
         for k in ('one_front', 'two_front', 'front_side')}
    p['copy_side'] = x['side'][:,0]
    # Here columns are equally weighted anatomical bands, not replicate photos.
    return summarize({k:100*(q-target) for k,q in p.items()},sex[ids],
                     [('front_side', k) for k in ('two_front','one_front','copy_side')])


def evaluate(frames, y, sex):
    if len(frames)!=len(y) or y.shape!=sex.shape or not np.isin(sex,[0,1]).all():
        raise ValueError('Invalid labels or record count')
    views = [profiles(r) for r in frames]
    if not all(len(f) and len(s) for f,s in views):
        raise ValueError('Expected both orientations for each original studio adult')
    result, models = {}, {}
    for label, group, first in [('random',views,False), ('first',views,True),
                                ('arm_separated',[profiles(r,True) for r in frames],False)]:
        ids = np.array([i for i,(f,s) in enumerate(group) if len(f)>=2 and len(s)])
        if len(ids)<40:
            raise ValueError('Insufficient paired coverage')
        x = stack([sample(*group[i],i,first) for i in ids])
        result[label] = benchmark(x,y[ids],sex[ids],ids%5,PAIR_TESTS)
        if label=='random':
            result[label]['refit'] = refit_interval(x,y[ids],ids%5)
            models['pair'] = {k:fit(x[k],y[ids]) for k in ('front_side','two_front','one_front')}
    pooled_x = stack([pooled(*r) for r in views])
    result['pooled'] = benchmark(pooled_x,y,sex,np.arange(len(y))%5,POOL_TESTS)
    result['held_side_geometry'] = reserved(views, sex)
    models['pooled'] = {k:fit(v,y) for k,v in pooled_x.items()}
    return result, models, pooled_x['side'][:,0]
