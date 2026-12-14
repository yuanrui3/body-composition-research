"""Extract complete views and locally supported torso-length ratios from rejected views."""
from pathlib import Path
import sys
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'v8'))
import views
import auxiliary
import field
import media
import portrait

MIN_BANDS = 2
LIMIT = .075


def local_widths(observations):
    result = np.full((len(observations),6),np.nan)
    for j, o in enumerate(observations):
        check = portrait.assess(o)
        if 'multiple_people' in check['reasons']:
            return None
        if set(check['reasons']) - auxiliary.LOCAL:
            continue
        ratios = auxiliary._local(o)
        span = o['joints'][11,0]-o['joints'][12,0]
        ratios[(ratios < .44) | (ratios > 1.42)] = np.nan
        result[j] = ratios * span
    return result


def merge(measured):
    """No interpolation. Demand three scales per version and bounded pooled deviation."""
    if len(measured)==0 or any(x is None for x in measured):
        return [None]*6
    arr = np.asarray(measured, float)
    if arr.ndim != 3 or arr.shape[1:] != (5,6):
        raise ValueError('Expected five scales and six bands')
    out = [None]*6
    for j in range(6):
        col = arr[:,:,j]
        keep = np.isfinite(col)
        if np.min(keep.sum(axis=1)) < field.MIN_PASSES:
            continue
        good = col[keep]
        value = np.median(good)
        if np.min(good)>0 and np.max(abs(good-value)) <= LIMIT:
            out[j] = float(value)
    return out


def count(values):
    return sum(x is not None for x in values)


def measure(image, detector, observations=None):
    def observe(rgb):
        return [media.observe(size,detector) for size in field.sizes(rgb)]
    if observations is None:
        observations = observe(image)
    row = views.describe(observations)
    row.update(partial=[None]*6, native_count=0)
    if row['portrait'] is not None or 'multiple_people' in row['reasons']:
        return row
    if set(portrait.assess(observations[0])['reasons']) - auxiliary.LOCAL:
        return row
    evidence = [local_widths(observations)]
    candidate = merge(evidence)
    row['native_count'] = count(candidate)
    if count(candidate) < MIN_BANDS:
        return row
    small = cv2.resize(image,None,fx=.97,fy=.97,interpolation=cv2.INTER_AREA)
    for img in (small,image[:,::-1],small[:,::-1]):
        evidence.append(local_widths(observe(img)))
        if evidence[-1] is None:
            row['reasons'] = ['multiple_people']
            return row
    row['partial'] = merge(evidence)
    return row
