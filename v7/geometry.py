"""One five-size measurement shared by the v6 comparator and the v7 study."""
from pathlib import Path
import sys

import numpy as np

V6 = Path(__file__).resolve().parents[1]/'v6'
sys.path.append(str(V6))
import field
import media
import portrait


def exterior(observation):
    """24 exterior widths over y=0.15–1.05 of torso length.

    Unlike the anatomical features, this includes arms touching the silhouette.
    A missing foreground exit or padded image border is never a measurement.
    """
    mask = observation['mask'][24:168]
    widths = np.zeros(len(mask), float)
    valid = np.ones(len(mask), bool)
    for sign in (-1, 1):
        side = mask[:, media.MID+sign*np.arange(media.MID)]
        end = (side < 128).argmax(axis=1)
        valid &= (end > 0) & (side[np.arange(len(end)), end] >= 0)
        widths += end
    if np.min(valid.reshape(24, 6).sum(1)) < 4:
        return None
    pixels = np.where(valid, widths-1, np.nan).reshape(24, 6)
    return np.nanmedian(pixels, axis=1)/media.UNIT


def features(observations, checks=None):
    if checks is None:
        checks = [portrait.assess(o) for o in observations]
    base = portrait.consensus(checks)
    p = portrait.design(base)
    row = dict(primary=checks[0]['accepted'], quality=checks[0].get('quality', 0.),
               passed_sizes=base['passed'], reasons=base['reasons'],
               portrait=None, contour=None)
    if p is None:
        row['reasons'] = base['reasons'] or ['missing_geometry']
        return row
    row['portrait'] = p.tolist()
    contours = [exterior(o) for o, v in zip(observations, checks)
                if v['accepted'] and v['outer'] is not None]
    keep = [v for v in contours if v is not None]
    if len(keep) < field.MIN_PASSES:
        row['reasons'] = ['incomplete_silhouette']
        return row
    center = np.median(keep, axis=0)
    # Large shifts can occur when the projected arm joins the torso.
    if np.max(np.median(abs(keep-center), axis=1)) > .10:
        row['reasons'] = ['unstable_silhouette']
        return row
    row['contour'] = center.tolist()
    return row


def measure(rgb, pose):
    return features([media.observe(q, pose) for q in field.sizes(rgb)])
