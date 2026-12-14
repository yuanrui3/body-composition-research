"""Visible hip and thigh outlines. Landmarks seed edge searches, never widths."""
import cv2
import numpy as np

import capture
import anatomy
from media import MID, UNIT

REGIONS = ('hip', 'thigh')
MIN_SCALES = 3
TOL = .075


def hand_limit(k, side, ys):
    """Projected inside limit for a forearm or hand, in pixels from the midline."""
    sign = 1-2*side
    limit = np.full(len(ys), np.inf)
    for j in (13, 17, 19, 21):
        a, b = k[[15+side, j+side], :2]
        if b[1] < a[1]:
            a, b = b, a
        covers = (ys >= a[1]-.05) & (ys <= b[1]+.055)
        x = sign*UNIT*np.interp(ys, [a[1], b[1]], [a[0], b[0]])
        limit[covers] = np.minimum(limit[covers], x[covers])
    return limit


def edge(mask, rgb, k, rows, side, seeds):
    """Find an observed mask edge or an interior RGB seam clear of a joined hand."""
    ix = np.arange(len(rows))
    rad = np.arange(MID)
    cols = MID+(1-2*side)*rad
    band = mask[rows[:, None], cols]
    seed = np.rint(seeds*UNIT).astype(int)
    if np.any((seed < 5) | (seed >= MID-8)):
        return np.zeros(len(rows), int), np.zeros(len(rows), bool)
    inside = band >= 128
    end = ((~inside) & (rad >= seed[:, None])).argmax(axis=1)
    limit = hand_limit(k, side, rows/UNIT)
    joined = end >= limit-.04*UNIT
    valid = (inside[ix, seed] & (end > seed+3) & (end < MID-4)
             & (band[ix, end] >= 0) & (band[ix, (end+3).clip(0, MID-1)] >= 0))
    pix = rgb[rows[:, None], cols]
    strength = np.sqrt(((pix[:, 6:]-pix[:, :-6])**2).mean(axis=2))
    strength = cv2.blur(strength, (1, 5))
    radius = rad[None, 3:-3]
    gap = limit[:, None]-radius
    delta = end[:, None]-radius
    direct = (abs(delta) <= 5) & (gap >= .035*UNIT)
    seam = (gap >= .045*UNIT) & (gap <= .175*UNIT) & (delta >= 4)
    possible = (np.where(joined[:, None], seam, direct) & (radius >= seed[:, None]+4)
                & (radius < .64*UNIT) & inside[:, :-6])
    best = np.argmax(np.where(possible, strength, -1.), axis=1)
    valid &= possible[ix, best] & (strength[ix, best] >= np.where(joined, 24, 12))
    edge_px = best+3
    adjacent = np.lib.stride_tricks.sliding_window_view(np.pad(edge_px, 2, mode='edge'), 5)
    valid &= abs(edge_px-np.median(adjacent, axis=1)) <= 6
    return edge_px, valid


def section(o, rgb, kind):
    k, mask = o['joints'], o['extended_mask']
    if kind == 'thigh':
        # Do not extrapolate a knee through an image boundary.
        knees = k[[25, 26]]
        if (knees[:, 2:].min() < .55 or not 1.5 <= knees[:, 1].mean() <= 2.14
                or abs(knees[0, 1]-knees[1, 1]) > .18
                or knees[0, 0]-knees[1, 0] < .13
                or np.max(abs(knees[:, 0]-k[[23, 24], 0])) > .31):
            return None
        xy = np.rint(knees[:, :2]*UNIT+[MID, 0]).astype(int)
        if (np.any(xy < 0) or np.any(xy >= mask.shape[::-1])
                or np.min(mask[xy[:, 1], xy[:, 0]]) < 128):
            return None
        length = knees[:, 1].mean()-1
        lo, hi = max(1.31, 1+.48*length), 1+.78*length
    else:
        lo, hi = 1.08, 1.29
    rows = np.arange(int(np.ceil(lo*UNIT)), int(np.floor(hi*UNIT))+1)
    if len(rows) < 11 or rows[-1] >= len(mask):
        return None
    sides, ok = [], np.ones(len(rows), bool)
    for side in (0, 1):
        hip, knee = k[[23+side, 25+side], :2]
        axis = np.full(len(rows), hip[0])
        if kind == 'thigh':
            axis = np.interp(rows/UNIT, [hip[1], knee[1]], [hip[0], knee[0]])
        e, valid = edge(mask, rgb, k, rows, side, axis*(1-2*side))
        ok &= valid
        sides.append(e)
    right, left = sides
    dx = np.arange(mask.shape[1])-MID
    use = (dx >= -left[:, None]) & (dx < right[:, None])
    fg = mask[rows] >= 128
    # Remove background between legs. Do not equate the thigh envelope with two leg widths.
    gaps = use & ~fg
    missing = gaps.sum(1)
    starts = fg & ~np.pad(fg[:, :-1], ((0, 0), (1, 0)))
    ok &= (np.sum(use & starts, axis=1) <= 2) & ~np.any(use & (mask[rows] < 0), axis=1)
    if kind == 'hip':
        ok &= (missing <= 8) & (abs(right-left) <= .19*UNIT)
    else:
        ok &= abs(right-left) <= .30*UNIT
    width = (left+right-missing)/UNIT
    ok &= (width > .26) & (width < 1.16)
    if ok.sum() < .45*len(rows):
        return None
    value = np.median(width[ok])
    if np.median(abs(width[ok]-value)) > .055:
        return None
    return float(value)


def single(o):
    blank = {k: None for k in REGIONS}
    if 'error' in o or anatomy._quality(o)[1]:
        return blank
    k = o['joints']
    if np.min(k[15:21, 2:]) < .45:
        return blank
    rgb = cv2.GaussianBlur(o['extended_rgb'].astype(np.float32), (5, 5), 1.)
    return {kind: section(o, rgb, kind) for kind in REGIONS}


def merge(values):
    keep = np.array([x for x in values if x is not None], float)
    if len(keep) < MIN_SCALES or not np.isfinite(keep).all() or min(keep) <= 0:
        return None
    value = np.median(keep)
    return float(value) if np.max(abs(keep-value)) <= TOL else None


def consensus(observations):
    if len(observations) != 5:
        raise ValueError('Expected five resizes')
    if any(o.get('error') == 'multiple_people' for o in observations):
        return {k: None for k in REGIONS}
    measured = [single(o) for o in observations]
    return {k: merge([r[k] for r in measured]) for k in REGIONS}
