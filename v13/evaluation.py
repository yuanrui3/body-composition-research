"""Test same-session shape corrections against the exact v10 held-out estimates.

Rows and labels use the original paired3 order. Each shape matrix contains one
row per adult. NaN marks unavailable information. Keep the private baseline in
memory so every variant uses the same v10 predictions and nested residuals.
"""
from collections import Counter
from dataclasses import dataclass
import json

import numpy as np

from v12 import anchor
from v12.anchor import stats, trial10

SCHEMA = 'v13-shape-on-v10-1'
PENALTY = .30
MIN_N = 40


@dataclass(frozen=True, repr=False)
class _Baseline:
    y: np.ndarray
    sex: np.ndarray
    front: dict
    held: list
    inner: list
    digest: str


def prepare(rows, y, sex):
    """Reproduce v10 once. Returns private intermediate values for evaluate_cached."""
    y, sex = np.array(y, dtype=float), np.array(sex)
    if (y.shape != (106,) or not ((y > 0) & (y < 100)).all() or sex.shape != y.shape
            or not np.isin(sex, [0, 1]).all() or sex.sum() != 51):
        raise ValueError('Expected matched adult labels in paired3 order')
    trial = trial10.Trial(rows, y)
    ids = trial.s.ids
    if not np.array_equal(ids, np.arange(len(y))):
        raise ValueError('Changed participant order')
    front, held = {}, []
    for f in anchor.FOLDS:
        hold = ids % 5 == f
        scores, bounds = anchor._baseline(trial, ids[~hold], ids[hold])
        if not scores.keys() <= set(ids[hold]) or not np.isfinite(list(scores.values())).all():
            raise ValueError('Invalid held-out scores')
        held.append((scores, bounds))
        front.update(scores)
    digest = anchor._verify(front, y, sex)
    print('Verified v10 baseline. Refitting inner v10 folds.', flush=True)
    inner = anchor._crossfit(trial, ids)
    if len(inner) != 5 or any(not row.keys() <= set(ids[ids % 5 != f])
                              for f, row in enumerate(inner)):
        raise ValueError('Held-out adult in a residual training fold')
    return _Baseline(y, sex, front, held, inner, digest)


def _fit(front, y, x, bounds, variant, digest):
    """Standardize only complete training profiles with held-out residuals."""
    ids = np.array(sorted(front), dtype=int)
    ids = ids[np.isfinite(x[ids]).all(axis=1)]
    n = len(ids)
    if n < MIN_N:
        return None, n
    a = x[ids]
    residual = y[ids]-np.array([front[i] for i in ids], float)
    if not np.isfinite(residual).all():
        raise ValueError('Invalid v10 residuals')
    center, scale = a.mean(0), a.std(0)
    # A constant band has no trainable effect and stays under its range guard.
    varying = scale > 1e-10
    if not varying.any():
        return None, n
    center[~varying] = a[0, ~varying]
    scale[~varying] = 1.
    z = (a-center)/scale
    z[:, ~varying] = 0.
    coef = np.linalg.solve(z.T@z+PENALTY*n*np.eye(a.shape[1]), z.T@residual)
    model = dict(schema=SCHEMA, variant=variant, n=n, framing='full', v10_sha256=digest,
                 research_only=True, field_validated=False, penalty=PENALTY,
                 reference_range=list(map(float, bounds)), low=a.min(0).tolist(),
                 high=a.max(0).tolist(), center=center.tolist(), scale=scale.tolist(),
                 coef=coef.tolist())
    return model, n


def _score(model, x, baseline):
    if not 0 < baseline < 100:
        raise ValueError('Need a supported full-frame v10 prediction')
    if model is None:
        return baseline, 'fit_unavailable'
    if (model['schema'] != SCHEMA or not MIN_N <= model['n'] <= 106
            or model['framing'] != 'full' or model['field_validated'] is not False
            or model['research_only'] is not True or model['penalty'] != PENALTY):
        raise ValueError('Incompatible shape correction')
    lo, hi = model['reference_range']
    if not 0 < lo <= baseline <= hi < 100 or lo >= hi:
        raise ValueError('Baseline outside reference range')
    arrays = np.asarray([model[k] for k in ('low','center','high','scale','coef')], float)
    if (arrays.ndim != 2 or arrays.shape[1] == 0 or not np.isfinite(arrays).all()
            or np.any(np.diff(arrays[:3], axis=0) < 0) or np.any(arrays[3] <= 0)):
        raise ValueError('Invalid shape weights')
    low, center, high, scale, coef = arrays
    if x is None:
        return baseline, 'shape_unavailable'
    a = np.asarray(x, float)
    if a.shape != coef.shape or np.isinf(a).any():
        raise ValueError('Invalid shape profile')
    if np.isnan(a).any():
        return baseline, 'shape_unavailable'
    if not ((a >= low) & (a <= high)).all():
        return baseline, 'feature_range'
    value = float(baseline+((a-center)/scale)@coef)
    if not lo <= value <= hi:
        return baseline, 'prediction_range'
    return value, None


def apply(model, x, baseline):
    """Return the adjusted score and whether the correction was used.

    The baseline must be an unrounded, supported, full-frame v10 score. A
    missing shape or a failed correction guard keeps the original score.
    """
    if model is not None and model['v10_sha256'] != trial10.v9.digest(trial10.OUT/'weights.json'):
        raise ValueError('Mismatched v10 weights')
    value, reason = _score(model, x, baseline)
    return value, reason is None


def _summary(base, candidate):
    """One paired loss difference per adult on the supplied common subset."""
    ids = np.array(sorted(candidate), dtype=int)
    a = np.array([base.front[i] for i in ids])-base.y[ids]
    b = np.array([candidate[i] for i in ids])-base.y[ids]
    delta = abs(b)-abs(a)
    report = {}
    for name, flag in stats.GROUPS:
        group = np.ones(len(base.sex), bool) if flag is None else base.sex == flag
        use = group[ids]
        entry = report[name] = dict(n=int(use.sum()), total=int(group.sum()))
        if use.sum() >= stats.MIN_CELL:
            entry.update(scores=dict(v10=stats.scores(a[use]), v13=stats.scores(b[use])),
                         change=stats.change(delta[use]), signed_shift=stats.interval((b-a)[use]))
    if min(report[k]['n'] for k in ('women', 'men')) >= stats.MIN_CELL:
        women, men = (delta[base.sex[ids] == s] for s in (1, 0))
        draws = stats.bootstrap(women)-stats.bootstrap(men, seed=8129)
        report['women_minus_men_change'] = stats.interval(women.mean()-men.mean(), draws)
    return report


def _compare(base, name, x):
    candidate, used, reasons, counts = {}, {}, Counter(), []
    for (front, bounds), training in zip(base.held, base.inner, strict=True):
        model, n = _fit(training, base.y, x, bounds, name, base.digest)
        counts.append(n)
        for i, score in front.items():
            value, reason = _score(model, x[i], score)
            candidate[i] = value
            if reason is None:
                used[i] = value
            else:
                reasons[reason] += 1
    if candidate.keys() != base.front.keys():
        raise ValueError('Lost a supported v10 session')
    report = dict(features=x.shape[1], complete_shapes=int(np.isfinite(x).all(1).sum()),
                  correction_training_counts=counts, fallback_counts=dict(reasons),
                  all_supported=_summary(base, candidate), shape_used=_summary(base, used))
    # Only after scoring fit the final shape correction to all eligible OOF errors.
    bounds = json.loads((trial10.v9.V8/'joint_weights.json').read_text())['joint']['reference_range']
    model, report['final_training_count'] = _fit(base.front, base.y, x, bounds, name, base.digest)
    return report, model


def _validate(variants):
    if not isinstance(variants, dict) or not variants:
        raise ValueError('Provide at least one shape variant')
    out = {}
    for name, matrix in variants.items():
        x = np.asarray(matrix, float)
        if (not isinstance(name, str) or not name or x.ndim != 2 or x.shape[0] != 106
                or not x.shape[1] or np.isinf(x).any()):
            raise ValueError('Expected one profile per adult with NaN for unavailable values')
        out[name] = x
    return out


def evaluate_cached(base, variants):
    """Run additional variants against an in-memory result of prepare()."""
    report = dict(schema=SCHEMA, v10_reproduced=True, v10_sha256=base.digest,
                  penalty=PENALTY, min_training=MIN_N, bootstrap=stats.N_RESAMPLES,
                  variants={})
    models = {}
    for name, x in _validate(variants).items():
        report['variants'][name], models[name] = _compare(base, name, x)
    return report, models


def evaluate(rows, y, sex, variants):
    """Return aggregate results and fits. No per-adult predictions are exported."""
    _validate(variants)
    return evaluate_cached(prepare(rows, y, sex), variants)
