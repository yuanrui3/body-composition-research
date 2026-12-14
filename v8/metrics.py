"""Aggregate paired errors only. Every statistic uses one vote per adult."""
import numpy as np

import views
import fusion


def delta(a, b):
    d = np.abs(a)-np.abs(b)
    return dict(**fusion.interval(d), better=int((d < -1e-9).sum()), worse=int((d > 1e-9).sum()))


def thirds(e, by):
    group = np.searchsorted(np.quantile(by, [1./3, 2./3]), by)
    return {k: float(e[group == j].mean()) for j, k in enumerate(('low','mid','high'))
            if (group == j).sum() >= 15}


def stats(p, y):
    err = p-y
    x = p-p.mean()
    return dict(mae=float(abs(err).mean()), bias=float(err.mean()),
                rmse=float(np.sqrt(np.mean(err**2))),
                p90=float(np.quantile(abs(err), .9)), missed_by_five=int((abs(err) >= 5.).sum()),
                slope=float((x@(y-y.mean()))/(x@x)) if x@x > 1e-9 else None,
                bias_by_reference=thirds(err, y), bias_by_prediction=thirds(err, p))


def panel(rows, target):
    out = dict(n=len(rows), views=sum(r['n'] for r in rows))
    if len(rows) < fusion.MIN_N:
        return out
    ids = np.array([r['i'] for r in rows])
    if len(np.unique(ids)) != len(rows):
        raise ValueError('Every adult must occur once')
    y = target[ids]
    p = {k: np.array([r['scores'][k] for r in rows]) for k in rows[0]['scores']}
    out['folds'] = np.bincount(ids%5, minlength=5).tolist()
    out['models'] = {k: stats(val,y) for k,val in p.items()}
    pairs = [(k,'v7') for k in p if k != 'v7'] + [
        ('joint','selected'), ('joint','joint_without_anatomy'), ('joint','uniform_set'),
        ('joint','quality_set'), ('joint','diverse_set'), ('joint_cal','joint'),
        ('joint_cal','v7_cal'), ('joint_cal','selected'), ('joint_cal','training_mean'),
        ('v7_cal','training_mean'), ('joint','training_mean'), ('v7_cal','v6_cal'),
        ('v7_cal','v6'), ('joint_cal','v6_cal'), ('joint_cal','v6'),
        ('diverse','quality')]
    out['delta'] = {a+'-'+b: delta(p[a]-y,p[b]-y) for a,b in pairs}
    return out


def singles(rows, target, matched):
    a, b, n = [], [], 0
    for r in rows:
        mask = r['anatomy_ok'] if matched else slice(None)
        v, u = r['v7_views'][mask], r['anatomy_views'][mask]
        if not len(v):
            continue
        n += len(v)
        y = target[r['i']]
        a.append(abs(v-y).mean())
        b.append(abs(u-y).mean())
    if len(a) < fusion.MIN_N:
        return dict(n=len(a), views=n)
    return dict(n=len(a), views=n, v7=float(np.mean(a)), anatomy=float(np.mean(b)),
                anatomy_minus_v7=delta(np.array(b),np.array(a)))


def pair_selection(rows, target):
    use = [r for r in rows if 'pairs' in r]
    if len(use) < fusion.MIN_N:
        return dict(n=len(use))
    y = target[[r['i'] for r in use]]
    p = {k: np.array([r['pairs'][k] for r in use]) for k in use[0]['pairs']}
    return dict(n=len(use), different_pairs=sum(r['changed'] for r in use),
                mae={k:float(abs(u-y).mean()) for k,u in p.items()},
                differences={a+'-'+b:delta(p[a]-y,p[b]-y) for a,b in (
                    ('diverse_joint','best_joint'), ('diverse_v7','best_v7'),
                    ('diverse_joint','diverse_v7'), ('best_joint','best_v7'))})


def intervals(rows, target, level):
    use = [r for r in rows if r['eligible']]
    out = dict(n=len(use), eligible_v7=len(rows), level=level)
    if len(use) < fusion.MIN_N:
        return out
    ids = np.array([r['i'] for r in use])
    if len(np.unique(ids)) != len(ids):
        raise ValueError('Duplicated interval test adult')
    y = target[ids]
    p = np.array([r['scores']['joint_cal'] for r in use])
    out['point'] = stats(p,y)
    scores = {}
    for k in ('constant','adaptive'):
        half = np.array([r[k] for r in use])
        miss = abs(y-p) - half
        # Central interval score. Penalize both width and misses, lower is better.
        scores[k] = 2*half+2/(1-level)*np.maximum(miss,0)
        out[k] = dict(covered=int((miss<=0).sum()), coverage=float((miss<=0).mean()),
                      mean_width=float(np.mean(2*half)),
                      width_deciles=np.quantile(2*half,[.1,.5,.9]).tolist(),
                      score=float(scores[k].mean()),
                      folds=[dict(n=int((ids%5==j).sum()),covered=int(((ids%5==j)&(miss<=0)).sum()))
                             for j in range(5)])
    out['adaptive_minus_constant_score'] = fusion.interval(scores['adaptive']-scores['constant'])
    return out


def transfer(study, targets, kind, names):
    """Check frozen scan ratios against local measurements, including coordinate shift."""
    use = [(i,ix) for (i,k),ix in study.sessions.items() if k == kind]
    if len(use) < fusion.MIN_N:
        return dict(n=len(use))
    if not np.isfinite(targets).all() or np.any(targets<=0):
        raise ValueError('Missing studio references')
    y = targets[[i for i,_ in use]]
    p = np.stack([study.anatomy[ix].mean(0) for _,ix in use])
    base = np.stack([targets[study.ids%5!=i%5].mean(0) for i,_ in use])
    results = {}
    for j,k in enumerate(names):
        error = p[:,j]-y[:,j]
        fixed = base[:,j]-y[:,j]
        results[k] = dict(mean_baseline_mae=float(abs(fixed).mean()), mae=float(abs(error).mean()),
                          bias=float(error.mean()), correlation=float(np.corrcoef(p[:,j],y[:,j])[0,1]),
                          difference=delta(error,fixed))
    return dict(n=len(use), measures=results)
