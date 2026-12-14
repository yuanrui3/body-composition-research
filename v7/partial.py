"""Geometry-only recovery of a torso profile. No fat labels or predictions."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT/'v6'))
import field
import field_study
import media
import portrait

IMAGES = ROOT/'samples/external/ara/images'
DETECTION = {'no_pose', 'low_pose_confidence'}
RETRY = field.RETRYABLE | DETECTION
DEV = 150


def alternate(rgb, pose, mode):
    """Keep center/width measurements tied to real pixels in the original image."""
    if mode == 'flip':
        # Horizontal reflection changes the detector input without adding pixels.
        # Portrait features are bilateral widths, so no left/right remapping is needed.
        return portrait.observe(np.ascontiguousarray(rgb[:, ::-1]), pose)
    if mode not in ('pad', 'tall'):
        raise ValueError('Unknown detector retry')
    h, w = rgb.shape[:2]
    y, x, b = (.2, .12, .4) if mode == 'tall' else (.1, .1, .1)
    top, side = round(y*h), round(x*w)
    expanded = cv2.copyMakeBorder(rgb, top, round(b*h), side, side, cv2.BORDER_CONSTANT,
                                  value=(127, 127, 127))
    detection = pose.infer(expanded)
    if detection is not None:
        joints, mask, ds, ps = detection
        joints = joints.copy()
        joints[:, :2] -= [side, top]
        detection = joints, mask[top:top+h, side:side+w], ds, ps
    # Align only the original crop. Negative sentinels for outside pixels are retained.
    return portrait.assess(media.align(rgb, detection, pose.det.ambiguous))


def summary(views):
    row = portrait.consensus(views)
    complete = portrait.design(row) is not None
    return dict(accepted=complete, reasons=row['reasons'] or (
        ['incomplete_geometry'] if not complete else []), passed_sizes=row['passed'],
                tested_sizes=len(field.SCALES), geometry_only=True)


def combine(images, views, pose, mode=None):
    """Retry an eligible failure once per size. Never replace an accepted measurement."""
    base = summary(views)
    result = dict(base, original_accepted=base['accepted'], original_reasons=base['reasons'],
                  original_passed_sizes=base['passed_sizes'], retry=None)
    primary = set(views[0]['reasons'])
    if (base['accepted'] or 'multiple_people' in base['reasons'] or primary - RETRY
            or base['passed_sizes'] == len(field.SCALES)):
        return result
    # One fixed treatment for this image. Never shop between methods by success.
    if mode is None:
        mode = 'pad' if primary & DETECTION else 'flip'
    merged = [alternate(image, pose, mode)
              if not v['accepted'] and not set(v['reasons']) - RETRY else v
              for image, v in zip(images, views, strict=True)]
    decision = summary(merged)
    if not merged[0]['accepted'] and primary & DETECTION and decision['accepted']:
        decision.update(accepted=False, reasons=['retry_primary_failed'])
    return dict(result, **decision, retry=mode)


def recover(rgb, pose):
    """Return only technical eligibility, never an estimate or an imputed profile."""
    images = list(field.sizes(rgb))
    return combine(images, [portrait.observe(im, pose) for im in images], pose)


def probe(item):
    dev, path = item
    pose = field_study.detector()
    rgb = media.photo(path)
    images = list(field.sizes(rgb))
    views = [portrait.observe(im, pose) for im in images]
    row = combine(images, views, pose)
    # Development variants describe the selection exercise. No tuning on the holdout.
    if dev:
        row['variants'] = {mode: combine(images, views, pose, mode)['accepted']
                           for mode in ('pad', 'tall', 'flip')}
    if row['accepted']:
        h, w = rgb.shape[:2]
        reduced = cv2.resize(rgb, (round(.97*w), round(.97*h)), interpolation=cv2.INTER_AREA)
        again = recover(reduced, pose)
        row['repeat'] = again['accepted']
        row['native_repeat'] = again['original_accepted']
    return row


def stats(rows):
    native = [r for r in rows if r['original_accepted']]
    extra = [r for r in rows if r['accepted'] and not r['original_accepted']]
    changed = sum(0 < r['original_passed_sizes'] < len(field.SCALES) for r in rows)
    return dict(images=len(rows), baseline_accepted=len(native),
                baseline_any_size=sum(r['original_passed_sizes'] > 0 for r in rows),
                baseline_size_disagreement=changed,
                attempted=dict(Counter(r['retry'] for r in rows if r['retry'])),
                additional=len(extra), additional_by_retry=dict(Counter(r['retry'] for r in extra)),
                combined_accepted=len(native)+len(extra),
                native_pass_again=sum(r['native_repeat'] for r in native),
                additional_pass_again=sum(r['repeat'] for r in extra),
                combined_pass_again=sum(r['repeat'] for r in native+extra))


def study():
    paths = list(IMAGES.glob('*.jpg'))
    if len(paths) != 299:
        raise ValueError('Expected 299 ARA JPEGs')
    paths.sort(key=lambda p: sha256(b'partial-v7/'+p.read_bytes()).digest())
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(probe, ((i < DEV, path) for i, path in enumerate(paths))))
    variants = {mode: sum(r['variants'][mode] for r in rows[:DEV])
                for mode in ('pad', 'tall', 'flip')}
    return dict(dataset='ARA', scope='Geometry only. No automated labels or fat percentages.',
                split='First 150 JPEGs by SHA256 of partial-v7/ plus file bytes for development. '
                      'Unknown subject grouping. The other 149 images are held out.',
                repeat='Among accepted images only, run the five-size checks again after 97% resize.',
                development_variants_total=variants,
                development=stats(rows[:DEV]), held_out=stats(rows[DEV:]), all=stats(rows))


if __name__ == '__main__':
    os.umask(0o077)
    result = study()
    out = Path(__file__).resolve().parent/'results'/'partial.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(result))
