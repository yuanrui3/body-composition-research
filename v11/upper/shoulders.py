"""Measure only observed upper silhouettes. No hip or standing-height normalization."""
import cv2
import numpy as np
from prepare import ROOT
import field

UNIT = 120
MID = 150
BANDS = 6
FIELDS = [f'span_{i}' for i in range(BANDS)] + [f'outer_{i}' for i in range(1, BANDS)]


def profile(mask, left, right, mass=False):
    """Continuous component around the midline. A sentinel beyond the frame is never an edge."""
    span = np.linalg.norm(left-right)
    axis = (left-right)/span
    basis = np.array([axis, [-axis[1], axis[0]]])*UNIT/span
    origin = (left+right)/2
    matrix = np.c_[basis, [MID, 0] - basis @ origin]
    src = cv2.warpAffine(mask, matrix, (2*MID+1, 94), borderValue=-2.)
    # Guard against a clipped shoulder and gaps between the neck and visible chest.
    if np.mean(src[:10, MID-56:MID+57] > .5) < .90 or np.mean(src[:, MID-10:MID+11] > .55) < .98:
        return None, 'mask_gap'
    rows = src[4:94]
    limits = []
    valid = np.ones(len(rows), bool)
    for sign in (-1, 1):
        side = rows[:, MID+sign*np.arange(MID+1)]
        if mass:
            occupied = side >= .5
            end = MID+1-occupied[:, ::-1].argmax(axis=1)
            end[~occupied.any(1)] = 0
            end = np.minimum(end, MID)
        else:
            end = (side < .5).argmax(axis=1)
        idx = np.arange(len(rows))
        # Require a real observed strip of background after each foreground exit.
        valid &= (end >= 28) & (end < 130)
        after = side[idx, np.minimum(end+2, MID)]
        valid &= (side[idx, end] >= 0) & (after >= 0) & (after < .50)
        limits.append(end)
    if min(valid.reshape(BANDS, -1).sum(1)) < 10:
        return None, 'missing_edge'
    a, b = limits
    asymmetry = abs(a-b)[valid]/UNIT
    if np.median(asymmetry) > .19 or np.quantile(asymmetry, .90) > .35:
        return None, 'asymmetric_outline'
    distances = np.maximum(rows, 0).sum(1) if mass else a+b-1
    widths = np.nanmedian(np.where(valid, distances, np.nan).reshape(BANDS, -1), axis=1)/UNIT
    if not (1.0 <= widths[0] <= 1.96) or min(widths) < .57 or max(widths) > 2.1:
        return None, 'implausible_outline'
    return widths, 'ok'


def observe(rgb, detection, ambiguous=False, mass=False):
    if ambiguous:
        return None, 'multiple_people'
    if detection is None:
        return None, 'no_pose'
    k, mask, ds, ps = detection
    # No landmark below the wrists is consumed, even for a complete photo.
    k = k[11:17]
    if not (np.isfinite(k).all() and np.isfinite(mask).all() and np.isfinite([ds, ps]).all()):
        return None, 'invalid_pose'
    if ds < .55 or ps < .75 or k[:2, 2:].min() < .85:
        return None, 'low_confidence'
    h, w = rgb.shape[:2]
    left, right = k[:2, :2]
    span = np.linalg.norm(left-right)
    if span < 45 or left[0]-right[0] < .97*span:
        return None, 'small_or_turned'
    if (k[:2, :2] < 3).any() or (k[:2, :2] > [w-4, h-4]).any():
        return None, 'shoulder_cut'
    axis = (left-right)/span
    xy = (k[:, :2]-(left+right)/2) @ np.array([axis, [-axis[1], axis[0]]]).T/span
    if k[2:4, 2:].min() < .50 or np.any(xy[2:4, 1] < .30):
        return None, 'elbow_unseen_or_raised'
    if abs(xy[2, 0]+xy[3, 0]) > .32 or abs(xy[2, 1]-xy[3, 1]) > .33:
        return None, 'asymmetric_arms'
    for j, sign in [(2, 1), (3, -1)]:
        if sign*xy[j, 0] < .32 or (min(k[j+2, 2:]) > .55 and
                                    xy[j+2, 1] < .85 and sign*xy[j+2, 0] < .44):
            return None, 'crossing'
    return profile(mask, left, right, mass)


def consensus(views):
    valid = [x for x, _ in views if x is not None]
    reasons = [r for _, r in views]
    out = dict(passes=len(valid), reason=reasons[0], features=None)
    if 'multiple_people' in reasons:
        return dict(out, reason='multiple_people')
    if reasons[0] != 'ok':
        return out
    if len(valid) < 3:
        return dict(out, reason='few_scales')
    center = np.median(valid, axis=0)
    diff = abs(valid-center)
    if diff.max() > .16 or np.median(diff, axis=1).max() > .08:
        return dict(out, reason='scale_disagreement')
    return dict(out, features=np.r_[center, center[1:]/center[0]].tolist())


def measure(rgb, pose, compare=False, mass=False):
    """Share pose inference with v7, but never share its hip-dependent features."""
    import geometry, media
    upper, base = [], []
    for im in field.sizes(rgb):
        detection = pose.infer(im)
        upper.append(observe(im, detection, pose.det.ambiguous, mass))
        if compare:
            base.append(media.align(im, detection, pose.det.ambiguous))
    out = consensus(upper)
    if compare:
        out['baseline'] = geometry.features(base)
    return out
