"""Participant-disjoint evaluation. No participant predictions leave the study."""
import numpy as np

from . import models
from v10 import analysis10 as stats


def crossfit(x, y, split_by=None):
    """The row number is the adult's original paired3 rank, before gating."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ids = np.arange(len(y))
    strata = np.zeros_like(ids) if split_by is None else np.asarray(split_by)
    if (x.ndim != 2 or x.shape[0] != len(ids) or not np.isfinite(x).all()
            or y.shape != ids.shape or strata.shape != ids.shape
            or not np.isin(strata, (0, 1)).all()):
        raise ValueError('Invalid participant arrays')
    values, allowed = np.full(len(y), np.nan), np.zeros(len(y), bool)
    for g in np.unique(strata):
        for f in range(5):
            train = (ids % 5 != f) & (strata == g)
            test = (ids % 5 == f) & (strata == g)
            if not test.any():
                continue
            if train.sum() < 2:
                raise ValueError('Insufficient training adults')
            m = models.fit(x[train], y[train])
            values[test], allowed[test] = models.predict(m, x[test])
    if not np.isfinite(values).all():
        raise ValueError('Incomplete cross-fit')
    return values, allowed


def stacked(base, records, shape):
    """Use the same training adults in all four arms of the v10 stack comparison."""
    scores = {k: np.full(len(base.y), np.nan) for k in
              ('records', 'v14', 'v10_records', 'v10_records_shape')}
    counts = []
    seen = set()
    if len(base.held) != 5 or len(base.inner) != 5:
        raise ValueError('Expected five outer folds')
    for f, ((test, _), train) in enumerate(zip(base.held, base.inner, strict=True)):
        if (len(train) < 40 or not test or any(i % 5 != f for i in test)
                or any(i % 5 == f for i in train) or seen.intersection(test)
                or any(base.front.get(i) != p for i, p in test.items())
                or any(i < 0 or i >= len(base.y) for i in (*train, *test))):
            raise ValueError('Unmatched or leaking v10 prediction')
        seen.update(test)
        counts.append(len(train))
        ids = np.array([*train, *test], int)
        cut = len(train)
        # The training scores come from fits excluding this outer fold AND
        # the scored adult's inner fold. Global test scores never train a stack.
        v = np.array([*train.values(), *test.values()], float)
        r, s = records[ids], shape[ids]
        for k, x in dict(records=r, v14=np.c_[r, s], v10_records=np.c_[r, v],
                         v10_records_shape=np.c_[r, v, s]).items():
            m = models.fit(x[:cut], base.y[ids[:cut]])
            scores[k][ids[cut:]] = models.predict(m, x[cut:])[0]
    if seen != set(base.front):
        raise ValueError('Missing test adults')
    return scores, counts


def summarize(y, sex, include, predictions, pairs):
    """Compare losses on the same adults. Suppress metrics in small groups."""
    if (include.dtype != bool or y.ndim != 1 or include.shape != y.shape
            or sex.shape != y.shape or not np.isin(sex, (0, 1)).all()):
        raise ValueError('Invalid test panel')
    errors = {}
    for k, p in predictions.items():
        if p.shape != y.shape or not np.isfinite(p[include] - y[include]).all():
            raise ValueError('Expected paired predictions')
        errors[k] = p[include] - y[include]
    deltas = {a+'_minus_'+b: abs(errors[a])-abs(errors[b]) for a, b in pairs}
    out = {}
    for group, flag in stats.GROUPS:
        use = np.ones(len(y), bool) if flag is None else sex == flag
        chosen = use[include]
        row = out[group] = dict(n=int(chosen.sum()), total=int(use.sum()))
        if row['n'] >= stats.MIN_CELL:
            row['scores'] = {k: stats.scores(e[chosen]) for k, e in errors.items()}
            row['change'] = {k: stats.change(d[chosen]) for k, d in deltas.items()}
    if min(out[k]['n'] for k in ('women', 'men')) >= stats.MIN_CELL:
        gap = out['women_minus_men_change'] = {}
        for k, d in deltas.items():
            w, m = (d[sex[include] == s] for s in (1, 0))
            gap[k] = stats.interval(w.mean()-m.mean(), stats.bootstrap(w)-stats.bootstrap(m, seed=8129))
    return out


def evaluate(base, raw, inputs):
    y, sex = base.y, base.sex
    records = models.design(raw)
    s = inputs['canonical']
    if (not np.array_equal(raw[:, 1], sex) or s.shape != (len(y), 6)
            or inputs['front'].shape != (len(y), 9)
            or inputs['binned'].shape != s.shape):
        raise ValueError('Invalid demographics or geometry')
    direct = dict(records=records, v14=np.c_[records, s], shape=s)
    pred, gates = {}, {}
    for name, x in direct.items():
        pred[name], gates[name] = crossfit(x, y)
    all_rows = np.ones(len(y), bool)
    matched = np.zeros(len(y), bool)
    v10 = np.full(len(y), np.nan)
    for i, p in base.front.items():
        matched[i] = True
        v10[i] = p
    direct_pairs = [('v14', 'records'), ('v14', 'shape')]
    full = summarize(y, sex, all_rows, pred, direct_pairs)
    stacks, train_n = stacked(base, records, s)
    common = dict(pred, v10=v10, v10_records=stacks['v10_records'],
                  v10_records_shape=stacks['v10_records_shape'])
    primary = [('v14', 'records'), ('v14', 'v10'), ('records', 'v10')]
    extra = [('v14', 'shape'), ('v10_records', 'records'), ('v14', 'v10_records'),
             ('v10_records_shape', 'v10_records'), ('v10_records_shape', 'v14'),
             ('v10_records_shape', 'records')]
    vs_v10 = [('v10_records', 'v10'), ('v10_records_shape', 'v10')]
    main = summarize(y, sex, matched, common, primary+extra+vs_v10)
    # These are secondary comparisons. Hold training coverage fixed for the stacks.
    same_training = summarize(y, sex, matched, stacks,
                              [('v14', 'records'), *extra[1:]])
    supported = matched & gates['records'] & gates['v14']
    guarded = summarize(y, sex, supported, dict(v10=v10, records=pred['records'],
                                                v14=pred['v14']), primary)
    coverage = {}
    for k, mask in dict(records=gates['records'], v14=gates['v14'], v10=matched,
                        common=supported).items():
        coverage[k] = {g: int(mask.sum() if flag is None else (mask & (sex == flag)).sum())
                       for g, flag in stats.GROUPS}
    controls = dict(records=pred['records'], v14=pred['v14'])
    # In a single-sex fit the interaction terms are either constant or
    # duplicate their main effects. Include each continuous term exactly once.
    continuous = records[:, 1:1+len(models.CONTINUOUS)]
    for k, x in dict(raw=raw, raw_shape=np.c_[raw, s], by_sex=continuous,
                     by_sex_shape=np.c_[continuous, s], front=np.c_[records, inputs['front']],
                     binned=np.c_[records, inputs['binned']]).items():
        controls[k] = crossfit(x, y, sex if k.startswith('by_sex') else None)[0]
    sensitivity = summarize(y, sex, matched, controls,
                            [('raw_shape', 'raw'), ('by_sex_shape', 'by_sex'),
                             ('v14', 'front'), ('v14', 'binned'), ('front', 'records'),
                             ('binned', 'records')])
    passed = all(main['women']['change'][k]['ci95'][1] < 0
                 for k in ('v14_minus_records', 'v14_minus_v10'))
    return dict(matched=main, full=full, coverage=coverage, guarded=guarded,
                stacked_same_train=same_training, stack_training_counts=train_n,
                controls=sensitivity, primary_passed=passed), direct, matched
