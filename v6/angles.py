"""Research on independently observed, stable lower silhouettes."""
from pathlib import Path
from hashlib import sha256
import cv2
import numpy as np
import anatomy
import field
import fusion
import guard
import media
import portrait

ROWS = np.arange(116, 170)
POSE_FLAGS = {'arm_crossing', 'raised_arm', 'arms_asymmetric'}
FIELDS = tuple(f'lower_band{i}' for i in range(1, 7)) + ('shoulder_span', 'hip_span')
SCHEMA = 'v6-lower-1'
WEIGHTS = portrait.WEIGHTS.with_name('lower_weights.json')


def outline(obs):
    """Measure the extent of the centre-connected foreground, including touching limbs.

    Each row needs both observed mask exits, supported by a local RGB transition.
    Never extrapolate the far side, subtract a guessed arm, or use the image border.
    """
    smooth = cv2.GaussianBlur(obs['rgb'].astype(np.float32), (5, 5), 1.)
    sides = []
    valid = np.ones(len(ROWS), bool)
    # Exclude padding throughout the contrast, Gaussian and box filter stencil.
    real = cv2.erode((obs['mask'] >= 0).astype(np.uint8), np.ones((9, 11), np.uint8))
    for sign in (-1, 1):
        cols = media.MID + sign*np.arange(media.MID)
        mask = obs['mask'][ROWS[:, None], cols]
        end = (mask < 128).argmax(axis=1)
        pix = smooth[ROWS[:, None], cols]
        strength = cv2.blur(np.sqrt(np.mean((pix[:, 6:]-pix[:, :-6])**2,axis=2)), (1, 5))
        radius = np.arange(3, media.MID-3)
        allowed = real[ROWS[:, None], cols[3:-3]].astype(bool)
        scores = np.where(allowed & (abs(radius-end[:, None]) <= 6), strength, -1.)
        peak = scores.argmax(1) + 3
        valid &= ((mask[np.arange(len(ROWS)), end] >= 0) & (end > 20)
                  & (end < .63*media.UNIT) & (scores.max(1) >= 12))
        sides.append(peak)
    blocks = [b[valid[b]] for b in np.split(np.arange(len(ROWS)), 6)]
    if min(map(len, blocks)) < 5 or valid.mean() < .75:
        return None
    radii = np.array([[np.median(side[b]) for b in blocks] for side in sides])/media.UNIT
    widths = radii.sum(axis=0)
    if (widths.min() < .36 or widths.max() > 1.03
            or np.max(abs(np.diff(radii))) > .10 or np.max(abs(np.diff(widths))) > .12
            or np.median(abs(radii[0]-radii[1])/widths) > .20):
        return None
    return widths


def single(obs):
    if 'error' in obs:
        return None, obs['error']
    m, issues, _ = anatomy._quality(obs)
    veto = [r for r in issues if r not in POSE_FLAGS]
    if veto:
        return None, veto[0]
    s, h = m['shoulder_span'], m['hip_span']
    # Crossing the upper torso alone does not remove a visible lower outline.
    k = obs['joints']
    for side, sign in ((0, 1), (1, -1)):
        path = k[[11+side, 13+side, 15+side], :2]
        for a, b in zip(path,path[1:]):
            p = np.linspace(a, b, 20)
            if np.any((p[:, 1] >= ROWS[0]/media.UNIT) & (p[:, 1] <= 1.07) & (sign*p[:, 0] < .20)):
                return None, 'arm_crossing'
    w = outline(obs)
    if w is None:
        return None, 'insufficient_lower_outline'
    return np.r_[w, s, h], None


def extract(observations):
    """Both routes share the exact same five detections."""
    checks = [portrait.assess(o) for o in observations]
    old = portrait.consensus(checks)
    full = portrait.design(old)
    row = dict(primary=checks[0]['accepted'], quality=checks[0].get('quality', 0.),
               original=full.tolist() if full is not None else None,
               original_reasons=old['reasons'], portrait_sizes=old['passed'],
               lower=None, passed_sizes=0, reasons=[])
    if any(o.get('error') == 'multiple_people' for o in observations):
        row['reasons'] = ['multiple_people']
        return row
    samples = [single(o) for o in observations]
    keep = [v for v, _ in samples if v is not None]
    row['passed_sizes'] = len(keep)
    if samples[0][0] is None or len(keep) < field.MIN_PASSES:
        row['reasons'] = [samples[0][1] if samples[0][0] is None else 'insufficient_lower_outline']
        return row
    center = np.median(keep, axis=0)
    if np.max(np.abs(keep-center)) > .075:
        row['reasons'] = ['unsteady_outline']
        return row
    row['lower'] = center.tolist()
    return row


def load_lower(path):
    m = portrait.load_study(path, SCHEMA, FIELDS)
    if m.get('pose_validated') is not False:
        raise ValueError('Unexpected pose validation claim')
    return m


def measure(rgb, pose):
    return extract([media.observe(image, pose) for image in field.sizes(rgb)])


def independent(row, research, details):
    """The preferred portrait fit never falls back after a failed numeric check."""
    is_portrait = row['original'] is not None
    method = 'portrait' if is_portrait else 'lower' if row['lower'] is not None else None
    diagnostics = dict(passed_sizes=row['portrait_sizes'] if is_portrait else row['passed_sizes'],
                       tested_sizes=len(field.SCALES), original_reasons=row['original_reasons'],
                       lower_sizes=row['passed_sizes'])
    result = dict(status='withheld', method=method, diagnostics=diagnostics, field_validated=False)
    if 'multiple_people' in row['reasons'] or method is None:
        return dict(result, reasons=row['reasons'] or ['no_usable_profile']), None
    if research is not True:
        return dict(result, status='quality_check_only', reasons=['research_not_enabled']), None
    try:
        model = portrait.load(portrait.WEIGHTS) if is_portrait else load_lower(WEIGHTS)
        fields = portrait.FIELDS if is_portrait else FIELDS
        x = guard._vector(row['original' if is_portrait else 'lower'], len(fields))
    except OSError:
        return dict(result, reasons=['weights_unavailable']), None
    except (ValueError, TypeError, ArithmeticError, KeyError):
        return dict(result, reasons=['incompatible_weights']), None
    if np.any(x < model['low']) or np.any(x > model['high']):
        return dict(result, reasons=['outside_training_range']), None
    with np.errstate(over='ignore', invalid='ignore'):
        value = float(fusion.apply(model, x))
    lo, hi = model['reference_range']
    if not lo <= value <= hi:
        return dict(result, reasons=['outside_reference_range']), None
    if details:
        diagnostics['features'] = dict(zip(fields, x.round(6).tolist()))
        diagnostics['studio_validation'] = model['validation']
    warning = 'No measured reference for everyday photos. Agreement cannot establish accuracy.'
    if not is_portrait:
        warning = ('Exploratory projection only. The lower outline can include touching arms or clothing. '
                   'Accuracy on rejected portraits and these poses is unknown. '+warning)
    result.update(status='research_only', reasons=[], reference_method=guard.REFERENCE,
                  experimental_bia_pct=round(value, 2), warning=warning)
    return result, value


def session(inputs, values):
    """Summarize distinct eligible portraits without changing any individual output."""
    result = dict(status='withheld', absolute_calibration=False, used_inputs=[])
    for code in ('multiple_people', 'duplicate_input'):
        if any(code in row['reasons'] for row in inputs):
            return dict(result, reasons=[code])
    used = [i for i, (row, value) in enumerate(zip(inputs, values, strict=True))
            if row.get('method') == 'portrait' and row['status'] == 'research_only' and value is not None]
    if len(used) < 2:
        return dict(result, reasons=['need_two_supported_portraits'])
    x = np.array([values[i] for i in used])
    mean = float(x.mean())
    gap = float(np.ptp(x))
    return dict(result, status='research_only', used_inputs=[i+1 for i in used], reasons=[],
                portrait_mean_bia_pct=round(mean, 2), spread_pp=round(gap, 3),
                largest_change_on_removal_pp=round(float(abs(x-mean).max()/(len(x)-1)), 3),
                warning='Only distinct portraits from one caller-specified visit. '
                        'The spread measures disagreement, not accuracy. No absolute correction.')


def analyze_many(paths, *, research=False, pose=None, details=False, same_session=False):
    paths = list(map(Path, paths))
    if not paths or any(not p.is_file() or p.suffix.lower() not in media.PHOTOS for p in paths):
        raise ValueError('Expected local stills')
    if same_session and len(paths) < 2:
        raise ValueError('A session needs at least two distinct stills')
    if pose is None:
        pose = media.make_pose()
    inputs, values, seen = [], [], set()
    for index, path in enumerate(paths, 1):
        rgb = media.photo(path)
        key = (rgb.shape, sha256(np.ascontiguousarray(rgb)).digest())
        if key in seen:
            row, value = dict(status='withheld', method=None, reasons=['duplicate_input']), None
        else:
            seen.add(key)
            row, value = independent(measure(rgb, pose), research, details)
        inputs.append(dict(input=index, **row))
        values.append(value)
    result = dict(protocol='view_study', field_validated=False, inputs=inputs)
    if same_session:
        result['session'] = (session(inputs, values) if research is True else
                             dict(status='quality_check_only', reasons=['research_not_enabled']))
    return result


def analyze(path, **kwargs):
    return analyze_many([path], **kwargs)['inputs'][0]
