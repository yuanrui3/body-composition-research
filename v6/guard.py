"""Score a quality-approved v6 torso profile only under the studio protocol."""
import json
from pathlib import Path

import numpy as np

import fusion


WEIGHTS = Path(__file__).resolve().parent / 'results' / 'weights.json'
SCHEMA = 'torso-v6-1'
REFERENCE = 'Tanita MC-980 BIA'
MODELS = {'photo', 'video', 'meta_photo', 'meta_video'}


def _vector(values, length):
    a = np.asarray(values)
    if a.shape != (length,) or a.dtype.kind not in 'fiu' or not np.isfinite(a).all():
        raise ValueError('Expected a finite numeric vector')
    return a.astype(float)


def _load(path, key, fields, dimension):
    w = json.loads(path.read_text(encoding='utf-8'))
    if (w['schema'] != SCHEMA or w['reference_method'] != REFERENCE
            or w['cohort'] != 'Movement_NoFace' or w['research_only'] is not True
            or not isinstance(w['models'], dict) or not w['models'].keys() <= MODELS):
        raise ValueError('Incompatible weights')
    if key not in w['models']:
        return None
    m = w['models'][key]
    if (m['fields'] != fields or m['kind'] != key.removeprefix('meta_')
            or m.get('experimental_cues') or type(m['n']) is not int
            or m['n'] < fusion.MIN_N or m['cv']['n'] != m['n']):
        raise ValueError('Incompatible model or validation sample')
    for name in ('low', 'high', 'center', 'scale', 'coef'):
        m[name] = _vector(m[name], dimension)
    limits = _vector(m['reference_range'], 2)
    errors = _vector([m['cv']['mae'], m['cv']['p90']], 2)
    if (np.any(m['scale'] <= 0) or np.any(m['low'] > m['high'])
            or type(m['intercept']) not in (float, int)
            or not 0 < limits[0] <= m['intercept'] <= limits[1] < 100
            or np.any(errors < 0)):
        raise ValueError('Invalid parameters')
    return m


def _withhold(reason):
    return dict(status='withheld', reasons=[reason])


def infer(profile, kind, *, research=False, studio=False, metadata=None, weights_path=None):
    """Select one explicit model, without imputation, cue substitution or fallback.

    The caller must supply None for failed geometry or video quality checks.
    Studio is a caller attestation. Input ranges cannot verify study conditions.
    Metadata, when supplied, is recorded age, female indicator, height cm, weight kg.
    """
    if kind not in ('photo', 'video'):
        return _withhold('unsupported_mode')
    if profile is None:
        return _withhold('no_usable_profile')
    try:
        x = _vector(profile, len(fusion.SHAPE))
        if np.any(x <= 0):
            raise ValueError('Nonpositive width')
    except (TypeError, ValueError, OverflowError):
        return _withhold('invalid_profile')

    key, fields = kind, list(fusion.SHAPE)
    if metadata is not None:
        key = 'meta_' + kind
        fields = list(fusion.META) + fields
        try:
            meta = _vector(metadata, len(fusion.META))
            row = dict(zip(fields, [*meta, *x]))
            x = np.asarray(fusion.design(row, fields))
            if not np.isfinite(x).all():
                raise ValueError('Nonfinite derived measurement')
        except (TypeError, ValueError, ArithmeticError):
            return _withhold('invalid_metadata')

    if research is not True:
        return dict(status='quality_check_only', reasons=['research_not_enabled'])
    if studio is not True:
        return _withhold('studio_protocol_required')
    try:
        m = _load(WEIGHTS if weights_path is None else Path(weights_path), key, fields, len(x))
    except OSError:
        return _withhold('weights_unavailable')
    except (KeyError, TypeError, ValueError, ArithmeticError):
        return _withhold('incompatible_weights')
    if m is None:
        return _withhold('model_unavailable')

    if np.any(x < m['low']) or np.any(x > m['high']):
        return _withhold('outside_training_range')
    with np.errstate(over='ignore', invalid='ignore'):
        value = float(fusion.apply(m, x))
    lo, hi = m['reference_range']
    if not lo <= value <= hi:
        return _withhold('outside_reference_range')
    result = dict(experimental_bia_pct=round(value, 1), study_n=m['n'],
                  study_mae_pp=round(m['cv']['mae'], 2),
                  study_p90_absolute_error_pp=round(m['cv']['p90'], 2))
    warning = ('Studio research only. Held-out errors summarize this cohort before range '
               'checks. Individual accuracy and transfer to other settings are unknown.')
    if kind == 'photo':
        warning += ' The photo model used one selected studio frame per participant.'
    return dict(status='research_only', reasons=[], reference_method=REFERENCE,
                outputs={key: result}, warning=warning)
