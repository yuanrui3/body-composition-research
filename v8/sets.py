"""Session features, fixed selection rules and fold-specific numerical support."""
import numpy as np

import views
import pooling
import fusion
import hybrid
import portrait_study

BASE = len(hybrid.FIELDS)
RIDGE = .30
KINDS = ('crop', 'full')


def pair_indices(q, pose):
    """Highest technical quality first. Compare another high-quality vs complementary pose."""
    if len(q) < 2:
        raise ValueError('Expected repeated views')
    quality = pooling.weights(q, pose, 'quality')
    best = int(np.argmax(quality))
    d = (pose-pose[best])/pooling.POSE_SCALE
    complement = 2. - np.exp(-.5*np.sum(d*d, axis=1))
    quality[best] = 0.
    return tuple(sorted((best, int(np.argmax(quality))))), tuple(
        sorted((best, int(np.argmax(quality*complement)))))


def designs(x, quality, pose):
    joint = pooling.design(x, quality, pose)
    return dict(uniform_set=x.mean(0),
                quality_set=pooling.weights(quality, pose, 'quality') @ x,
                diverse_set=joint[:-4],
                joint_without_anatomy=np.r_[joint[:BASE], joint[-4:]], joint=joint)


def diagnostics(q, pose, estimated):
    w = pooling.weights(q, pose, 'diverse')
    return [float(np.sqrt(w @ (estimated-w@estimated)**2)), float(q.mean()), len(q)**-.5]


def fit_anchor(x, contour, y, owner, kind, training):
    """Reproduce v6 and v7 only on supplied adults, including inner tuning."""
    X, ids = x[training], owner[training]
    H = X[:, :BASE]
    options = hybrid.choose(H, y, ids, kind[training])
    return dict(v6=portrait_study.fit(H[:, :12], y, ids, np.ones(len(ids))),
                v7=hybrid.fit(H, y, ids, *options),
                anatomy=hybrid.fit(X, y, ids, *options),
                contour_low=contour[training].min(0).tolist(),
                contour_high=contour[training].max(0).tolist())


def supported(anchor, x, contour):
    old, ok6 = portrait_study.score(anchor['v6'], x[:, :12])
    p, ok7 = portrait_study.score(anchor['v7'], x[:, :BASE])
    a, oka = portrait_study.score(anchor['anatomy'], x)
    ok = (ok6 & ok7 & (contour >= anchor['contour_low']).all(1)
          & (contour <= anchor['contour_high']).all(1))
    return dict(v6=old, v7=p, anatomy=a, ok=ok, anatomy_ok=oka & ok)


def accepts(m, features, score):
    lo, hi = m['reference_range']
    return bool(np.all(features >= m['low']) and np.all(features <= m['high'])
                and lo <= score <= hi)


def group_prediction(models, vectors, q, pose, v7, anatomy):
    out = {key: float(fusion.apply(m, vectors[key])) for key, m in models.items()}
    out.update(v7=float(v7.mean()), selected=float(v7[np.argmax(q)]),
               anatomy=float(anatomy.mean()),
               quality=float(pooling.weights(q, pose, 'quality')@v7),
               diverse=float(pooling.weights(q, pose, 'diverse')@v7))
    return out
