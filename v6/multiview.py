"""Participant-balanced ridge regression on repeated six-band observations."""
import json
from pathlib import Path

import numpy as np

import fusion
import guard

SCHEMA = 'v6-album-1'
WEIGHTS = Path(__file__).resolve().parent/'results'/'multiview_weights.json'
PENALTY = 2.0
COUNTS = tuple(range(1, 9))


def matrix(views):
    x = np.asarray(views)
    if (x.ndim != 2 or not len(x) or x.shape[1] != len(fusion.SHAPE)
            or x.dtype.kind not in 'fiu' or not np.isfinite(x).all() or np.any(x <= 0)):
        raise ValueError('Invalid six-band input')
    return x.astype(float)


def fit(groups, targets, penalty=PENALTY):
    """Minimize mean error squared plus penalty times within-person variance.

    One unit of weight per person. At 1 this is the average per-frame squared
    error within each person. At 2 there is one extra unit of agreement loss.
    Center and scale always use the training participants' mean profiles.
    """
    if (len(groups) != len(targets) or len(groups) < 2
            or not np.isfinite(penalty) or penalty < 0):
        raise ValueError('Check participant and target counts or penalty')
    x = [matrix(g) for g in groups]
    y = np.array([fusion.number('reference_pct', t) for t in targets])
    means = np.array([g.mean(axis=0) for g in x])
    model = fusion.fit(means, y, list(fusion.SHAPE))
    scale = model['scale']
    z = (means - model['center']) / scale
    gram = z.T @ z + .03 * len(y) * np.eye(z.shape[1])
    for g, center in zip(x, means):
        deviations = (g - center) / scale
        gram += penalty * (deviations.T @ deviations) / len(g)
    coef = np.linalg.solve(gram, z.T @ (y - model['intercept']))
    # Require every photo in the album to have support, even when a pair
    # of extreme values could have an apparently plausible average.
    all_views = np.concatenate(x)
    return dict(model, coef=coef.tolist(), penalty=penalty,
                low=all_views.min(0).tolist(), high=all_views.max(0).tolist(),
                reference_range=[float(y.min()), float(y.max())])


def supported(model, x):
    """One boolean per input view, before any averaging."""
    return ((x >= model['low']) & (x <= model['high'])).all(axis=-1)


def _load(path):
    model = json.loads(path.read_text(encoding='utf-8'))
    if (model['schema'] != SCHEMA or model['cohort'] != 'Movement_NoFace'
            or model['reference_method'] != guard.REFERENCE or model['research_only'] is not True
            or model['fields'] != list(fusion.SHAPE) or model['penalty'] != PENALTY
            or type(model['n']) is not int or model['n'] < fusion.MIN_N
            or not isinstance(model['validation'], dict)):
        raise ValueError('Unexpected multiview weights')
    for name in ('center', 'scale', 'low', 'high', 'coef'):
        model[name] = guard._vector(model[name], len(fusion.SHAPE))
    lo, hi = guard._vector(model['reference_range'], 2)
    if (np.any(model['scale'] <= 0) or np.any(model['low'] <= 0)
            or np.any(model['center'] < model['low']) or np.any(model['center'] > model['high'])
            or type(model['intercept']) not in (int, float) or not 0 < lo <= model['intercept'] <= hi < 100):
        raise ValueError('Invalid model parameters')
    return model


def infer_album(profiles, *, studio=False, research=False, weights_path=None):
    """Called only after the album decoder checks distinct, accepted, 960x540 stills."""
    if research is not True:
        return dict(status='quality_check_only', reasons=['research_not_enabled'])
    if studio is not True:
        return guard._withhold('studio_protocol_required')
    try:
        x = matrix(profiles)
    except (TypeError, ValueError, OverflowError):
        return guard._withhold('invalid_profile')
    if len(x) < 2 or len(x) not in COUNTS:
        return guard._withhold('unsupported_album_size')
    try:
        m = _load(WEIGHTS if weights_path is None else Path(weights_path))
        cv = m['validation'].get(str(len(x)))
        if cv is None:
            return guard._withhold('unsupported_album_size')
        if (type(cv['n']) is not int or not fusion.MIN_N <= cv['n'] <= m['n']
                or type(cv['mae']) not in (int, float) or not 0 <= cv['mae'] < 100):
            raise ValueError('Invalid validation evidence')
    except OSError:
        return guard._withhold('weights_unavailable')
    except (TypeError, ValueError, ArithmeticError, KeyError):
        return guard._withhold('incompatible_weights')
    if not supported(m, x).all():
        return guard._withhold('outside_training_range')
    with np.errstate(over='ignore', invalid='ignore'):
        value = float(fusion.apply(m, x.mean(axis=0)))
    lo, hi = m['reference_range']
    if not lo <= value <= hi:
        return guard._withhold('outside_reference_range')
    result = dict(experimental_bia_pct=round(value, 1), photos=len(x), study_n=cv['n'],
                  study_mae_pp=round(cv['mae'], 2))
    return dict(status='research_only', reasons=[], reference_method=guard.REFERENCE,
                outputs=dict(album=result),
                warning='Studio research only. MAE is for random sets of frames from one recording '
                        'before range checks. Separate photo sessions and field accuracy are untested.')
