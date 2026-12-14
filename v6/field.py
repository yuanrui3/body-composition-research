"""Repeatability checks for one nonstudio photo, including partial-body framing."""
from collections import Counter

import cv2
import numpy as np

import anatomy
import media


# Fixed small changes to the decoded input. These are neither new people nor
# independent views. Reuse the outline consistency tolerances from anatomy.pool.
SCALES = (100, 98, 96, 94, 92)
MIN_PASSES = 3
RETRYABLE = {'unresolved_boundary', 'unstable_outline'}
FAILURES = {
    'few_stable_scales': 'Fewer than three of five sizes yielded a usable outline.',
    'scale_disagreement': 'The measured outline changes too much after small resizes.',
}


def capture_advice(issues, fraction):
    """Framing prompts only. The one-third cue has no effect on accept/reject or fitting."""
    if 'multiple_people' in issues:
        return 'Use a photo with one person in view.'
    if set(issues) & {'arm_crossing', 'raised_arm', 'arms_asymmetric', 'arm_hidden', 'not_frontal', 'lean_or_twist'}:
        return 'Face the camera squarely with relaxed arms clear of the waist.'
    if 'torso_too_small' in issues or 'blur' in issues:
        return 'Use a sharper, higher-resolution original with clear shoulder and hip edges.'
    if 'exposure' in issues:
        return 'Use even light and a contrasting background.'
    if issues or (fraction is not None and fraction > 1/3):
        return 'Prefer the uncropped original with the full height visible, including both hips.'
    return None


def assess(rgb, pose, *, details=False):
    """Re-detect from pixels. Never pad or reconstruct a missing shoulder or hip."""
    result = inspect(rgb, pose, details=details)[1]
    length = result['primary_metrics'].get('torso_px')
    fraction = None if length is None else length / rgb.shape[0]
    if fraction is not None:
        result['torso_length_per_image_height'] = round(fraction, 4)
    advice = capture_advice(result['reasons'], fraction)
    if advice:
        result['capture_advice'] = advice
    return result


def inspect(rgb, pose, *, details=False):
    """Return the original and consensus measurements for paired evaluation."""
    views = [anatomy.assess(media.observe(image, pose)) for image in sizes(rgb)]
    return views[0], consensus(views, details=details)


def sizes(rgb):
    """Apply the same five resizes in both the study and the CLI."""
    h, w = rgb.shape[:2]
    for pct in SCALES:
        if pct == 100:
            yield rgb
        else:
            size = (max(1, round(w*pct/100)), max(1, round(h*pct/100)))
            yield cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)


def consensus(views, *, details=False):
    """Check an ordered set of five independently measured scales."""
    if len(views) != len(SCALES):
        raise ValueError('Expected one measurement at each scale')
    base = views[0]
    widths = [v['widths'] for v in views if v['accepted']]
    rejected = Counter(r for v in views for r in v['reasons'])
    issues = [r for r in base['reasons'] if r not in RETRYABLE]
    if rejected['multiple_people'] and 'multiple_people' not in issues:
        issues.append('multiple_people')
    if len(widths) < MIN_PASSES:
        issues.extend(r for r in base['reasons'] if r not in issues)
        issues.append('few_stable_scales')
    result = dict(accepted=False, reasons=issues,
                  warnings=sorted({r for v in views for r in v['warnings']}),
                  primary_accepted=base['accepted'], primary_reasons=base['reasons'],
                  primary_metrics=base['metrics'], passed_sizes=len(widths),
                  tested_sizes=len(views), rejections_by_size=dict(rejected))
    if details:
        result['sizes'] = [dict(percent=p, accepted=v['accepted'], reasons=v['reasons'])
                           for p, v in zip(SCALES, views)]
    if len(widths) >= MIN_PASSES:
        center = np.median(widths, axis=0)
        dev = abs(widths - center)
        result['max_band_deviation'] = round(float(dev.max()), 5)
        if np.max(np.median(dev, axis=1)) > .075 or dev.max() > .165:
            issues.append('scale_disagreement')
        if not issues:
            result.update(accepted=True, widths=center.tolist())
    return result
