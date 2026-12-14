"""Person-level affine bias correction and split-conformal prediction intervals.

Use one row per adult and one framing per fit. See uncertainty.md for the
required separation of training, interval calibration and evaluation people.
"""
import math

import numpy as np


SCHEMA = 'v8-affine-scale-1'
FIELDS = ('within_set_sd_pp', 'technical_quality', 'inverse_sqrt_views')
MIN_N = 20
FLOORS = np.array([.1, .01, .02])
MIN_SCALE, MAX_SCALE = .5, 2.


def _numeric(values, shape):
    x = np.asarray(values)
    if x.shape != shape or x.dtype.kind not in 'iuf' or not np.isfinite(x).all():
        raise ValueError('Expected finite numeric values of the indicated shape')
    return x.astype(float)


def _vector(values, minimum=1):
    x = np.asarray(values)
    if x.ndim != 1 or x.size < minimum:
        raise ValueError('Expected a vector with enough independent people')
    return _numeric(x, x.shape)


def _features(values, n):
    x = _numeric(values, (n, len(FIELDS)))
    if np.any(x < 0) or np.any(x[:, 1:] > 1):
        raise ValueError('Invalid session diagnostics')
    return x


def validate(model):
    """Check a serialized fit before using it. Interval radii are stored separately."""
    keys = {'schema', 'n', 'fields', 'raw_mean', 'target_mean', 'slope', 'center', 'scale', 'coef'}
    if (type(model) is not dict or set(model) != keys or model['schema'] != SCHEMA
            or model['fields'] != list(FIELDS) or type(model['n']) is not int
            or model['n'] < MIN_N):
        raise ValueError('Invalid calibration model')
    for key in ('raw_mean', 'target_mean', 'slope'):
        if type(model[key]) not in (int, float) or not math.isfinite(model[key]):
            raise ValueError('Invalid calibration coefficient')
    if not .5 <= model['slope'] <= 1.5:
        raise ValueError('Invalid calibration slope')
    _features([model['center']], 1)
    sd = _numeric(model['scale'], (len(FIELDS),))
    _numeric(model['coef'], (len(FIELDS),))
    if np.any(sd < FLOORS):
        raise ValueError('Invalid diagnostic scaling')
    return model


def fit(pred, y, diagnostics):
    """Fit on inner out-of-fold predictions from the proper training people."""
    p = _vector(pred, MIN_N)
    y = _numeric(y, p.shape)
    d = _features(diagnostics, len(p))
    # Penalize deviation from the identity slope. A constant predictor gets
    # slope one and the same intercept correction as any other predictor.
    x = p-p.mean()
    delta = np.mean(x*(y-p))/(np.mean(x*x)+4.)
    slope = float(np.clip(1.+delta, .5, 1.5))
    error = np.abs(y-(y.mean()+slope*x))
    center = d.mean(0)
    sd = np.maximum(d.std(0), FLOORS)
    z = (d-center)/sd
    relative = (error-error.mean())/max(error.mean(), 1.)
    gram = z.T@z/len(p) + 2.*np.eye(len(FIELDS))
    coef = np.linalg.solve(gram, z.T@relative/len(p))
    return validate(dict(schema=SCHEMA, fields=list(FIELDS), n=len(p),
                         raw_mean=float(p.mean()), target_mean=float(y.mean()), slope=slope,
                         center=center.tolist(), scale=sd.tolist(), coef=coef.tolist()))


def predict(model, pred, diagnostics):
    """Return unrounded point estimates and relative interval half-widths."""
    m = validate(model)
    p = _vector(pred)
    d = _features(diagnostics, len(p))
    adjusted = m['target_mean'] + m['slope']*(p-m['raw_mean'])
    z = (d-m['center'])/m['scale']
    relative = 1. + z @ m['coef']
    if not np.isfinite(adjusted).all() or not np.isfinite(relative).all():
        raise ValueError('Nonfinite calibration output')
    return adjusted, np.clip(relative, MIN_SCALE, MAX_SCALE)


def radii(y, adjusted, scales, level=.9):
    """Use disjoint calibration adults to set both conformal half-width factors."""
    ref = _vector(y)
    p = _numeric(adjusted, ref.shape)
    scales = _numeric(scales, ref.shape)
    if (np.any(scales < MIN_SCALE) or np.any(scales > MAX_SCALE)
            or not isinstance(level, (int, float, np.floating)) or not 0 < level < 1):
        raise ValueError('Invalid interval calibration inputs')
    rank = math.ceil((len(ref)+1)*float(level))
    if rank > len(ref):
        raise ValueError('Too few independent calibration adults for a finite radius')
    error = np.abs(ref-p)
    out = {name: float(np.partition(values, rank-1)[rank-1])
           for name, values in [('constant', error), ('adaptive', error/scales)]}
    if not all(math.isfinite(r) for r in out.values()):
        raise ValueError('Nonfinite calibration radius')
    return out
