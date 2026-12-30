"""Equal-person ridge regression with an optional within-visit variance penalty."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve

RIDGE = .004


def groups(x, ids):
    counts = np.bincount(ids)
    if not np.all(counts >= 2) or not np.isfinite(x).all():
        raise ValueError('Missing frames or nonfinite features')
    avg = np.zeros((len(counts), x.shape[1]))
    np.add.at(avg, ids, x)
    return avg / counts[:, None]


def regional(x, name):
    if x.ndim != 3 or x.shape[1] != 6 or not np.isfinite(x).all():
        raise ValueError('Six finite regions required')
    if name == 'pool':
        return x.mean(1)
    if name == 'contrast':
        return (x - x.mean(1, keepdims=True)).reshape(len(x), -1)
    if name == 'angles':
        a, b = np.triu_indices(6, 1)
        return (x @ x.transpose(0, 2, 1))[:, a, b]
    if name == 'full':
        return x.reshape(len(x), -1)
    raise ValueError('Unknown feature block')


def prep(x, ids, name):
    # x contains training frames only. For geometry, pass already extracted rows.
    rows = x if name == 'geometry' else regional(x, name)
    means = groups(rows, ids)
    center = means.mean(0)
    centered = means - center
    p = dict(name=name, center=center)
    if name == 'contrast':
        val, u = np.linalg.eigh(centered @ centered.T)
        if val[-8] <= 1e-12:
            raise ValueError('Insufficient contrast rank')
        p['axes'] = (u[:, -8:].T @ centered) / np.sqrt(val[-8:, None])
        centered = centered @ p['axes'].T
    blocks = 6 if name in ('geometry', 'full') else 1
    scale = np.sqrt((centered.reshape(len(means), blocks, -1)**2).sum(2).mean(0)*blocks)
    p['scale'] = np.repeat(np.maximum(scale, 1e-8), centered.shape[1]//blocks)
    return p


def encode(p, x):
    rows = x if p['name'] == 'geometry' else regional(x, p['name'])
    a = rows - p['center']
    if 'axes' in p:
        a = a @ p['axes'].T
    return a / p['scale']


def design(rows, ids, penalty):
    means = groups(rows, ids)
    if not penalty:
        return means
    dev = rows - means[ids]
    return np.vstack([means, dev*np.sqrt(penalty/np.bincount(ids)[ids, None])])


class Fit:
    """Reuse the same base ridge solve when testing multiple small blocks."""
    def __init__(self, base, ids, y, penalty):
        self.n = len(y)
        if len(np.bincount(ids)) != self.n or not np.isfinite(y).all() or penalty < 0:
            raise ValueError('Invalid training rows')
        self.penalty, self.ids = penalty, ids
        self.x = design(base, ids, penalty)
        self.reg = RIDGE*self.n
        gram = self.x @ self.x.T + self.reg*np.eye(len(self.x))
        self.inv = cho_solve(cho_factor(gram), np.eye(len(gram)))
        self.intercept = float(y.mean())
        self.dual = self.inv[:, :self.n] @ (y-self.intercept)

    def solve(self, extra=None, perm=None):
        if extra is None:
            return self.dual, np.empty(0)
        z = design(.5*extra, self.ids, self.penalty)
        if perm is not None:
            z[:self.n] = z[perm]
        iz = self.inv @ z
        gamma = np.linalg.solve(np.eye(z.shape[1])+z.T @ iz, z.T @ self.dual)
        return self.dual-iz @ gamma, .5*gamma
