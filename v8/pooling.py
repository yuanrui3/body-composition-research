"""Permutation-invariant features for several supported views from one visit."""
import numpy as np


# Distances use the five landmark differences from views.describe, in torso lengths.
POSE_SCALE = (.10, .10, .075, .20, .20)
EXTRA = ('torso_width_rms_spread', 'shoulder_width_rms_spread',
         'side_profile_rms_spread', 'pose_diversity')


def fields(names):
    """Ordered feature names for the joint regression."""
    names = tuple(names)
    if (len(names) not in (16, 19) or not all(isinstance(k, str) and k for k in names)
            or len(set(names)) != len(names)):
        raise ValueError('Expected 16 or 19 distinct view features')
    return tuple('pooled_'+name for name in names) + EXTRA


def _numeric(values):
    a = np.asarray(values)
    if a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
        raise ValueError('Expected finite numeric view data')
    return a.astype(float, copy=False)


def _inputs(q, pose):
    q, pose = _numeric(q), _numeric(pose)
    if (q.ndim != 1 or len(q) < 2 or pose.shape != (len(q), len(POSE_SCALE))
            or np.any((q < 0) | (q > 1))):
        raise ValueError('Expected at least two quality scores in [0, 1] and aligned poses')
    return q, pose


def _pool(q, pose, mode):
    """Inputs are in canonical order. Each view counts itself in local pose density."""
    if mode == 'mean':
        return np.full(len(q), 1./len(q)), None
    if mode not in ('quality', 'diverse'):
        raise ValueError('Unknown pooling method')
    weight = np.exp2(10*(q-q.max()))
    diversity = None
    if mode == 'diverse':
        # A burst of near-identical poses should share influence. Bound temporary
        # storage by computing rows in blocks for larger collections.
        n = len(q)
        density = np.empty(n)
        block = max(1, 65536//n)
        for start in range(0, n, block):
            rows = slice(start, start+block)
            with np.errstate(over='ignore'):
                delta = (pose[rows, None, :]-pose[None, :, :])/POSE_SCALE
                d2 = np.einsum('ijk,ijk->ij', delta, delta)
            density[rows] = np.exp(-.5*d2).sum(axis=1)
        weight /= density
        # Average dissimilarity over distinct pairs, excluding the diagonal.
        diversity = float((n-density).mean()/(n-1))
    return weight/weight.sum(), diversity


def weights(q, pose, mode):
    """Return one normalized weight per input, in the caller's original order."""
    q, pose = _inputs(q, pose)
    order = np.lexsort(np.column_stack((q, pose)).T[::-1])
    result = np.empty(len(q))
    result[order] = _pool(q[order], pose[order], mode)[0]
    return result


def design(x, q, pose):
    """Pool all view features and encode disagreements for a separately fitted model."""
    q, pose = _inputs(q, pose)
    x = _numeric(x)
    if x.shape not in ((len(q), 16), (len(q), 19)):
        raise ValueError('Expected one extended or original v7 feature vector per view')
    # Resolve ties with the measurements themselves. This fixes the accumulation
    # order even when two photos have identical pose and quality descriptors.
    order = np.lexsort(np.column_stack((q, pose, x)).T[::-1])
    weight, diversity = _pool(q[order], pose[order], 'diverse')
    x = x[order]
    with np.errstate(over='ignore', invalid='ignore'):
        # Center relative to a real view to give exactly zero spread for repeats.
        residual = x-x[0]
        offset = weight @ residual
        variance = weight @ np.square(residual-offset)
        spread = np.sqrt([variance[:6].mean(), variance[6:12].mean(),
                          variance[12:16].mean()])
        result = np.concatenate((x[0]+offset, spread, [diversity]))
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite joint features')
    return result
