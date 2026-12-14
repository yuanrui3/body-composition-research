"""Aggregate adult-level changes in absolute error. No paths or individual outputs."""
import numpy as np

N_RESAMPLES = 4000
MIN_CELL = 15
GROUPS = (('all', None), ('women', 1), ('men', 0))


def bootstrap(values, seed=8128):
    rng = np.random.default_rng(seed)
    return rng.choice(values, (N_RESAMPLES, len(values))).mean(axis=1)


def interval(values, draws=None):
    if draws is None:
        draws = bootstrap(values)
    return dict(mean=float(np.mean(values)), ci95=np.quantile(draws, [.025, .975]).tolist())


def scores(errors):
    return dict(mae=float(np.abs(errors).mean()), bias=float(errors.mean()),
                rmse=float(np.sqrt(np.mean(errors**2))))


def change(values):
    return dict(**interval(values), helped=int((values < -1e-9).sum()),
                hurt=int((values > 1e-9).sum()), unchanged=int((abs(values) <= 1e-9).sum()))


def summarize(rows, y, sex, arms, pairs):
    ids = np.array([r['i'] for r in rows], dtype=int)
    if len(ids) != len(set(ids)) or not np.isin(sex, [0, 1]).all():
        raise ValueError('Repeated adult or invalid sex field')
    report = {}
    errors = {k: np.array([r['pred'][k] for r in rows])-y[ids] for k in arms}
    if not all(np.isfinite(v).all() for v in errors.values()):
        raise ValueError('Missing or invalid predictions')
    diffs = {a+'_minus_'+b: abs(errors[a])-abs(errors[b]) for a, b in pairs}
    for name, flag in GROUPS:
        use = sex == flag if flag is not None else np.ones(len(sex), bool)
        mask = use[ids]
        entry = report[name] = dict(n=int(mask.sum()), total=int(use.sum()))
        if rows and 'used' in rows[0]:
            for region in ['hip', 'thigh']:
                j = int(region == 'thigh')
                entry[region+'_visible'] = sum(int(r['counts'][j] > 0) for r, keep in zip(rows, mask) if keep)
                entry[region+'_used'] = sum(int(region in r['used']) for r, keep in zip(rows, mask) if keep)
            entry['both_used'] = sum(int(len(r['used']) == 2) for r, keep in zip(rows, mask) if keep)
            entry['any_used'] = sum(int(bool(r['used'])) for r, keep in zip(rows, mask) if keep)
        if mask.sum() < MIN_CELL:
            continue
        entry['scores'] = {k: scores(e[mask]) for k, e in errors.items()}
        entry['change'] = {k: change(d[mask]) for k, d in diffs.items()}
        base = 'v9' if 'v9' in errors else 'torso'
        entry['signed_shift'] = interval((errors['both']-errors[base])[mask])
    if min(report[k]['n'] for k in ('women', 'men')) >= MIN_CELL:
        gaps = {}
        for k, d in diffs.items():
            f, m = d[sex[ids] == 1], d[sex[ids] == 0]
            draws = bootstrap(f)-bootstrap(m, 8129)
            gaps[k] = interval(f.mean()-m.mean(), draws)
        report['women_minus_men_change'] = gaps
    return report


def matched(rows, y, sex):
    arms = ['v9', 'hip', 'thigh', 'both', 'single_lower']
    pairs = [(k, 'v9') for k in arms[1:]]+[('both', k) for k in arms[1:] if k != 'both']
    repeated = [r for r in rows if len(r['used']) == 2 and min(r['counts']) >= 2]
    shared = [r for r in repeated if r['complete'] >= 2 and len(r['single_used']) == 2]
    return dict(supported=summarize(rows, y, sex, arms, pairs),
                both_repeated=summarize(repeated, y, sex, arms, pairs),
                shared_with_single=summarize(shared, y, sex, arms, pairs))


def restricted(rows, y, sex):
    """Common complete frames, no v7/BodyM features and no v9 numerical filter."""
    dataset = []
    for i, frames in enumerate(rows):
        use = [r for r in frames if r['contour'] is not None and all(r['lower'].values())]
        if len(use) < 2:
            continue
        def fields(r):
            from extension import vector
            torso = np.array(r['portrait'])[[0, 1, 2, 3, 6, 7, 8, 9]]
            return np.r_[torso, vector(r)]
        x = np.stack([fields(r) for r in use])
        best = x[max(range(len(x)), key=lambda j: (use[j]['technical'], *x[j]))]
        dataset.append((i, np.median(x, axis=0), best))
    if len(dataset) < 50:
        return dict(n=len(dataset), women=int(sum(sex[i] for i, _, _ in dataset)),
                    reason='insufficient_training_support')
    ids, pooled, one = map(np.asarray, zip(*dataset))
    designs = dict(torso=pooled[:, :8], hip=pooled[:, :10], thigh=np.c_[pooled[:, :8], pooled[:, 10:]],
                   both=pooled, single_lower=np.c_[pooled[:, :8], one[:, 8:]],
                   single_all=one, single_torso=one[:, :8])
    records = []
    for f in range(5):
        train = ids % 5 != f
        if train.sum() < 40:
            return dict(n=len(dataset), reason='insufficient_training_support')
        pred = {}
        target = y[ids[train]]
        for key, x in designs.items():
            mean, scale = x[train].mean(0), x[train].std(0)
            z = (x-mean)/np.where(scale > 1e-9, scale, 1.)
            u = z[train]
            coef = np.linalg.solve(u.T@u+.30*len(u)*np.eye(u.shape[1]), u.T@(target-target.mean()))
            pred[key] = target.mean()+z[~train]@coef
        for j, i in enumerate(ids[~train]):
            records.append(dict(i=i, pred={k: v[j] for k, v in pred.items()}))
    pairs = [(k, 'torso') for k in ('hip', 'thigh', 'both')]
    pairs += [('both', k) for k in ('hip', 'thigh', 'single_lower', 'single_all')]
    pairs += [('torso', 'single_torso')]
    return summarize(records, y, sex, designs, pairs)
