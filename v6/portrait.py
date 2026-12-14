"""Independent comparisons of stills using a fit evaluated on studio crops."""
import json
from pathlib import Path

import numpy as np

import anatomy
import field
import fusion
import guard
import media

CLOSE_PP = 1.0
SCHEMA = 'v6-portrait-1'
WEIGHTS = Path(__file__).resolve().parent/'results'/'portrait_weights.json'
ANCHORS = ('torso_length', 'outer_shoulders')
FIELDS = tuple(f'band{i}_per_{ref}' for ref in ANCHORS for i in range(1, 7))


def observe(rgb, pose):
    return assess(media.observe(rgb, pose))


def assess(obs):
    """Apply the original portrait checks to one aligned observation."""
    v = anatomy.assess(obs)
    if v['accepted']:
        # Span of the foreground including upper arms just below shoulder level.
        # Reject missing or truncated rows rather than inferring a shoulder.
        mask = obs['mask'][8:25]
        spans = []
        for row in mask:
            index = np.flatnonzero(row >= 128)
            if (len(index) and index[0] > 0 and index[-1] < len(row)-1
                    and row[index[0]-1] >= 0 and row[index[-1]+1] >= 0):
                spans.append((index[-1]-index[0]+1)/media.UNIT)
        v['outer'] = float(np.median(spans)) if len(spans) >= 12 else None
    return v


def measure(rgb, pose, primary=None):
    sizes = field.sizes(rgb)
    first = next(sizes)
    views = [observe(first, pose) if primary is None else primary]
    views.extend(observe(image, pose) for image in sizes)
    return consensus(views)


def consensus(views):
    check = field.consensus(views)
    out = dict(accepted=check['accepted'], passed=check['passed_sizes'], reasons=check['reasons'])
    if out['accepted']:
        out['scales'] = [dict(w=v['widths'], s=v['metrics']['shoulder_span'],
                              o=v['outer'], q=v['quality'])
                         for v in views if v['accepted']]
    return out


def measurements(row):
    """Return the original six measurements and the twelve new ratios."""
    if not row['accepted']:
        return None
    values = row['scales']
    complete = [v for v in values if v['o'] is not None]
    if len(complete) < field.MIN_PASSES:
        return None
    # Relative variation in the additional normalization must be small.
    outer = np.array([v['o'] for v in complete], float)
    if not np.isfinite(outer).all() or min(outer) <= 0 or np.ptp(outer) > .10*np.median(outer):
        return None
    features = []
    for view in complete:
        w = guard._vector(view['w'], 6)
        # Recover the width per torso length from the measured edge span,
        # cancelling the original joint-distance normalization.
        length_scaled = w * view['s']
        features.append(np.concatenate([w, length_scaled, length_scaled / view['o']]))
    a = np.asarray(features)
    if np.any(a <= 0) or not np.isfinite(a).all():
        return None
    return np.median(a, axis=0)


def design(row):
    x = measurements(row)
    return None if x is None else x[6:]


def load(path):
    return load_study(path, SCHEMA, FIELDS)


def load_study(path, schema, fields):
    """Check a single explicitly requested study schema and feature order."""
    m = json.loads(path.read_text(encoding='utf-8'))
    if (m['schema'] != schema or m['reference_method'] != guard.REFERENCE
            or m['cohort'] != 'Movement_NoFace' or m['research_only'] is not True
            or m['field_validated'] is not False or m['fields'] != list(fields)
            or type(m['n']) is not int or m['n'] < fusion.MIN_N):
        raise ValueError('Invalid study')
    for name in ('low', 'high', 'scale', 'center', 'coef'):
        m[name] = guard._vector(m[name], len(fields))
    lo, hi = guard._vector(m['reference_range'], 2)
    if (np.any(m['low'] <= 0) or np.any(m['scale'] <= 0)
            or np.any(m['center'] < m['low']) or np.any(m['center'] > m['high'])
            or type(m['intercept']) not in (float, int) or not 0 < lo <= m['intercept'] <= hi < 100):
        raise ValueError('Incompatible fit')
    cv = m['validation']
    if (type(cv['n']) is not int or not fusion.MIN_N <= cv['n'] <= m['n']
            or any(type(cv[key]) not in (float, int)
                   for key in ('mae_pp', 'training_mean_mae_pp', 'p90_pp'))
            or not 0 <= cv['mae_pp'] < cv['training_mean_mae_pp'] < 100
            or not 0 <= cv['p90_pp'] < 100):
        raise ValueError('No supporting validation')
    return m


def supported_score(model, x):
    """Return the unrounded score only within both fitted ranges."""
    if np.any(x < model['low']) or np.any(x > model['high']):
        return None, 'outside_training_range'
    with np.errstate(over='ignore', invalid='ignore'):
        value = float(fusion.apply(model, x))
    lo, hi = model['reference_range']
    if not lo <= value <= hi:
        return None, 'outside_reference_range'
    return value, None


def compare(paths, *, research=False, details=False, pose=None, weights_path=None):
    """Score each unique image independently. Comparison never changes a score."""
    paths = list(map(Path, paths))
    if not 1 <= len(paths) <= 2 or any(
            p.suffix.lower() not in media.PHOTOS or not p.is_file() for p in paths):
        raise ValueError('Expected one or two local stills')
    pixels = [media.photo(path) for path in paths]
    if len(pixels) == 2 and np.array_equal(*pixels):
        return guard._withhold('duplicate_input')
    if pose is None:
        pose = media.make_pose()
    rows = [measure(image, pose) for image in pixels]
    profiles = [design(row) for row in rows]
    result = dict(protocol='portrait_study', independent=True, field_validated=False,
                  inputs=[dict(accepted=x is not None, passed_sizes=r['passed'],
                               tested_sizes=len(field.SCALES),
                               reasons=r['reasons'] or (['incomplete_geometry'] if x is None else []))
                          for r, x in zip(rows, profiles)])
    if any(x is None for x in profiles):
        return dict(result, **guard._withhold('no_usable_profile'))
    if research is not True:
        return dict(result, status='quality_check_only', reasons=['research_not_enabled'])
    try:
        model = load(WEIGHTS if weights_path is None else Path(weights_path))
    except OSError:
        return dict(result, **guard._withhold('weights_unavailable'))
    except (ValueError, TypeError, ArithmeticError, KeyError):
        return dict(result, **guard._withhold('incompatible_weights'))
    values = []
    for x, info in zip(profiles, result['inputs']):
        value, reason = supported_score(model, x)
        if reason:
            return dict(result, **guard._withhold(reason))
        values.append(value)
        if details:
            info['features'] = dict(zip(FIELDS, x.round(6).tolist()))
    result.update(status='research_only', reasons=[], reference_method=guard.REFERENCE,
                  outputs=[dict(input=i, experimental_bia_pct=round(v, 2))
                           for i, v in enumerate(values, 1)],
                  training_participants=model['n'], studio_crop_test=model['validation'],
                  warning='These are model outputs on the BIA scale. Only studio frames and crops '
                          'were evaluated. Agreement cannot establish the actual body-fat percentage.')
    if len(values) == 2:
        gap = abs(values[0]-values[1])
        result['comparison'] = dict(gap_pp=round(gap, 3), tolerance_pp=CLOSE_PP,
                                    within_tolerance=gap <= CLOSE_PP)
    return result
