"""Training-only standardization and residual fitting for v10."""
import numpy as np
from lower import REGIONS

PENALTY = .30
MIN_N = 40
FIELDS = tuple(k+suffix for k in REGIONS for suffix in ('_per_length', '_per_waist'))


def vector(row):
    """One view. The two central torso bands supply the width denominator."""
    w = float(np.mean(row['portrait'][2:4]))
    if not np.isfinite(w) or w <= 0:
        raise ValueError('Invalid torso scale')
    values = []
    for region in REGIONS:
        v = row['lower'][region]
        if v is None:
            values += [np.nan, np.nan]
        else:
            if type(v) not in (float, int) or not 0 < v < 1.16:
                raise ValueError('Invalid lower measurement')
            values += [v, v/w]
    return np.array(values)


def pool(rows):
    """A median per visible region. Multiple resizes never enter this function."""
    x = np.stack([vector(row) for row in rows])
    if len(x) < 2:
        raise ValueError('Need multiple torso views')
    q = np.array([row['technical'] for row in rows])
    seen = np.isfinite(x[:, ::2])
    both = np.flatnonzero(seen.all(axis=1))
    pooled = np.full(4, np.nan)
    for j in range(2):
        if seen[:, j].any():
            part = slice(2*j, 2*j+2)
            pooled[part] = np.median(x[seen[:, j], part], axis=0)
    single = np.full(4, np.nan)
    if len(both):
        best = max(both, key=lambda i: (q[i], *x[i]))
        single = x[best]
    return dict(x=pooled, single=single, counts=seen.sum(axis=0), complete=len(both),
                distinct=int(seen.any(axis=1).sum()))


def train(rows, target, regions=REGIONS):
    ids = [row['i'] for row in rows]
    if len(set(ids)) != len(ids) or len(ids) < MIN_N:
        raise ValueError('Require unique training adults')
    x = np.stack([r['x'] for r in rows])
    y = target[ids]-np.array([r['baseline'] for r in rows])
    if not np.isfinite(y).all() or np.isinf(x).any():
        raise ValueError('Non-finite residuals or measurements')
    z = np.zeros_like(x, dtype=float)
    blocks = {}
    for j, name in enumerate(REGIONS):
        cols = slice(2*j, 2*j+2)
        a = x[:, cols]
        use = np.isfinite(a).all(axis=1)
        if name not in regions or use.sum() < MIN_N:
            continue
        b = a[use]
        scale = b.std(axis=0)
        if np.any(scale < 1e-8) or np.any(b <= 0):
            raise ValueError('Degenerate region')
        z[use, cols] = (b-b.mean(0))/scale
        blocks[name] = dict(n=int(use.sum()), center=b.mean(0).tolist(), scale=scale.tolist(),
                            low=b.min(0).tolist(), high=b.max(0).tolist())
    coef = np.linalg.solve(z.T@z+PENALTY*len(x)*np.eye(x.shape[1]), z.T@y)
    return dict(n=len(x), blocks=blocks, coef=coef.tolist())


def apply(model, x, baseline, bounds):
    """Fall back to the unchanged score when unsupported. No clipping or extrapolation."""
    x = np.asarray(x, float)
    if x.shape != (4,) or np.isinf(x).any() or not bounds[0] <= baseline <= bounds[1]:
        raise ValueError('Invalid score or shape')
    z = np.zeros(4)
    used = []
    for j, name in enumerate(REGIONS):
        b = model['blocks'].get(name)
        cols = slice(2*j, 2*j+2)
        pair = x[cols]
        if b and np.all((pair >= b['low']) & (pair <= b['high'])):
            z[cols] = (pair-b['center'])/b['scale']
            used.append(name)
    value = float(baseline+z@model['coef'])
    if not bounds[0] <= value <= bounds[1]:
        return baseline, []
    return value, used
