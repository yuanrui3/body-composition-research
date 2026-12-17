"""Secondary geometry validation, independent of the model for BIA.

Targets are measured waist and hip circumferences divided by measured height.
The unfitted waist-to-hip comparison uses corresponding section ratios.
Only dimensionless aggregate errors leave this module.
"""
from hashlib import sha256

import numpy as np
from scipy.special import ellipe

from v6.legacy5.core import oof
from v12.anchor import stats, trial10

ARMS = ('front', 'binned', 'canonical')
RIDGE = .03


def perimeter(diameters):
    """Ellipse perimeter for full perpendicular diameters, in the same units."""
    major = diameters.max(axis=-1)
    minor = diameters.min(axis=-1)
    return 2 * major * ellipe(1 - (minor / major)**2)


def _references(source, y, sex):
    records = trial10.capture.studio.cohort(source)
    keys = sorted(records, key=lambda k: sha256(('paired3/' + k).encode()).digest())
    def field(name):
        return np.array([records[k][name] for k in keys], float)
    if (len(keys) != 106 or not np.array_equal(y, field('fat'))
            or not np.array_equal(sex, field('female')) or not np.isin(sex, [0, 1]).all()
            or sex.sum() != 51 or not np.isfinite(y).all()):
        raise ValueError('BIA or sex differs from the ordered studio cohort')
    values = np.column_stack([field(k) for k in ('waist', 'hip', 'h')])
    if not np.isfinite(values).all() or np.min(values) <= 0:
        raise ValueError('Invalid studio measurements')
    return values[:, :2] / values[:, 2:]


def _groups(sex):
    for name, value in stats.GROUPS:
        yield name, np.ones_like(sex, bool) if value is None else sex == value


def _summarize(target, preds, ids, sex):
    errors = {k: p - target for k, p in preds.items()}
    if not all(e.shape == (len(ids),) and np.isfinite(e).all() for e in errors.values()):
        raise ValueError('Invalid held-out estimates')
    out = {}
    for name, group in _groups(sex):
        keep = group[ids]
        r = out[name] = dict(n=int(keep.sum()), total=int(group.sum()))
        if r['n'] >= stats.MIN_CELL:
            r['scores'] = {k: stats.scores(e[keep]) for k, e in errors.items()}
            r['change'] = {
                'canonical_minus_' + k:
                    stats.change(abs(errors['canonical'][keep]) - abs(errors[k][keep]))
                for k in ('front', 'binned')
            }
    return out


def evaluate(source, y, sex, shapes):
    """Compare nine waist-to-hip section profiles on the same complete adults.

    Row i always denotes the same participant in paired3 order. The front input
    has shape (106,9). Both ellipse inputs have shape (106,9,2). NaNs indicate
    unavailable measurements. Only reference checks touch BIA.
    """
    sex = np.asarray(sex)
    refs = _references(source, np.asarray(y), sex)
    values, valid = {}, {}
    for key in ARMS:
        v = np.asarray(shapes[key], float)
        expected = (106, 9) if key == 'front' else (106, 9, 2)
        if v.shape != expected or np.isinf(v).any() or (v <= 0).any():
            raise ValueError('Expected positive section diameters or widths, or NaN')
        valid[key] = np.isfinite(v).reshape(106, -1).all(1)
        values[key] = v
    common = np.logical_and.reduce(list(valid.values()))
    ids = np.flatnonzero(common)
    folds = ids % 5
    coverage = {
        name: dict(total=int(group.sum()), common=int((group & common).sum()),
                   **{k: int((group & v).sum()) for k, v in valid.items()})
        for name, group in _groups(sex)
    }
    result = dict(units='dimensionless ratios', coverage=coverage, ridge=RIDGE,
                  bootstrap=stats.N_RESAMPLES, folds=np.bincount(folds, minlength=5).tolist(),
                  validation_only=True)
    if len(ids) < stats.MIN_CELL:
        return dict(result, reason='insufficient_common_coverage')
    x = {k: v[ids] if k == 'front' else perimeter(v[ids]) for k, v in values.items()}
    waist, hip = refs[ids].T
    # Levels .60, .70, .80 versus 1.10 and 1.20 along the aligned torso.
    raw = {k: a[:, 2:5].mean(1) / a[:, -2:].mean(1) for k, a in x.items()}
    result['raw_waist_hip'] = _summarize(waist / hip, raw, ids, sex)
    if set(folds) != set(range(5)):
        return dict(result, reason='missing_a_fixed_fold')
    fitted = {k: oof(a, refs[ids], folds, alpha=RIDGE) for k, a in x.items()}
    for j, label in enumerate(('waist_per_height', 'hip_per_height')):
        preds = {k: v[:, j] for k, v in fitted.items()}
        result[label] = _summarize(refs[ids, j], preds, ids, sex)
    return result
