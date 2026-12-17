"""Ridge designs for supplied records and same-session, pose-normalized shape."""
import numpy as np
from v6.legacy5 import model as ridge
from v13 import shape

SCHEMA = 'v14-records-3d-1'
FIELDS = ('age', 'female', 'height_cm', 'weight_kg')
CONTINUOUS = ('age', 'height_cm', 'weight_kg', 'bmi', 'bmi_squared')
RECORDS = ('female', *CONTINUOUS, *('female_x_'+k for k in CONTINUOUS))
COLUMNS = dict(records=RECORDS, v14=RECORDS+shape.FEATURES)


def design(raw):
    """The exact v6 encoding, using only the four declared fields."""
    raw = np.asarray(raw, float)
    if (raw.ndim != 2 or raw.shape[1] != 4 or not len(raw)
            or not np.isfinite(raw).all() or not np.isin(raw[:, 1], [0, 1]).all()
            or np.any((raw[:, 0] < 18) | (raw[:, 0] > 120)) or np.any(raw[:, 2:] <= 0)):
        raise ValueError('Expected complete supplied adult records')
    with np.errstate(over='raise', divide='raise', invalid='raise'):
        return ridge.metadata(*raw.T)


def fit(x, y):
    if x.ndim != 2 or y.shape != (len(x),) or not ((y > 0) & (y < 100)).all():
        raise ValueError('Invalid reference or design')
    return dict(ridge.fit(x, y), reference_range=[float(y.min()), float(y.max())])


def predict(m, x):
    """Return unmodified predictions for the study and separate support flags."""
    values = ridge.apply(m, x)
    if not np.isfinite(values).all():
        raise ValueError('Invalid predictions')
    inside = ((x >= m['low']) & (x <= m['high'])).all(axis=1)
    lo, hi = m['reference_range']
    return values, inside & (values >= lo) & (values <= hi)


def validate(m, name):
    width = len(COLUMNS[name])
    a = np.asarray([m[k] for k in ('low', 'center', 'high', 'scale', 'coef')], float)
    lo, hi = m['reference_range']
    if (m['n'] != 106 or a.shape != (5, width) or not np.isfinite(a).all()
            or (np.diff(a[:3], axis=0) < 0).any() or (a[3] <= 0).any()
            or not 0 < lo < m['intercept'] < hi < 100):
        raise ValueError('Invalid fitted model')
