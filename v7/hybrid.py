"""Anatomy plus an independently learned, front-to-side silhouette representation."""
from hashlib import sha256
from pathlib import Path

import numpy as np

import geometry
import fusion
import guard
import portrait
import portrait_study


HERE = Path(__file__).resolve().parent
WEIGHTS = HERE/'results'/'hybrid_weights.json'
SCHEMA = 'v7-hybrid-1'
FIELDS = (*portrait.FIELDS, *(f'side_region_{i}' for i in range(1, 5)))
GRID = [(ridge, stability) for ridge in (.01, .03, .10, .30) for stability in (0., .5, 2.)]


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def design(anatomy, contour, encoder):
    import silhouette
    side = silhouette.encode(encoder, contour)
    features = np.concatenate((anatomy, side), axis=-1)
    if features.shape[-1] != len(FIELDS) or not np.isfinite(features).all():
        raise ValueError('Invalid visual features')
    return features


def fit(x, y, people, ridge, stability):
    """Give each participant one vote. Penalize variability of their predictions."""
    model = portrait_study.fit(x, y, people, np.ones(len(x)), penalty=ridge)
    model.update(ridge=ridge, stability=stability)
    if not stability:
        return model
    z = (x-model['center'])/model['scale']
    unique, inverse, counts = np.unique(people, return_inverse=True, return_counts=True)
    w = 1/(len(unique)*counts[inverse])
    centers = np.zeros((len(unique), x.shape[1]))
    np.add.at(centers, inverse, z/counts[inverse, None])
    residual = z-centers[inverse]
    lhs = (z.T*w) @ z + stability*(residual.T*w) @ residual + ridge*np.eye(x.shape[1])
    rhs = (z.T*w) @ (y[people]-model['intercept'])
    model['coef'] = np.linalg.solve(lhs, rhs).tolist()
    return model


def choose(x, y, people, kind):
    """Four inner person folds. Select on losses before range checks to avoid cherry-picking."""
    unique, owner = np.unique(people, return_inverse=True)
    split = owner % 4
    if len(unique) < 8:
        raise ValueError('Insufficient inner folds')
    predictions = np.empty((len(x), len(GRID)))
    for fold in range(4):
        test = split == fold
        train = ~test
        for j, options in enumerate(GRID):
            m = fit(x[train], y, people[train], *options)
            predictions[test, j] = fusion.apply(m, x[test])
    # Each participant gets equal total weight. Average the eligible full/crop
    # conditions separately. Reward both independent and session accuracy.
    loss = []
    for i in unique:
        conditions = []
        for name in ('full', 'crop'):
            e = predictions[(people == i) & (kind == name)]-y[i]
            if len(e):
                conditions.append((abs(e).mean(0)+abs(e.mean(0)))/2)
        loss.append(np.mean(conditions, axis=0))
    return GRID[int(np.argmin(np.mean(loss, axis=0)))]


def load(path=WEIGHTS, encoder_path=None):
    """Bind to the reviewed encoder and v6 comparator and fail closed on incompatible files."""
    import silhouette
    encoder_path = silhouette.WEIGHTS if encoder_path is None else Path(encoder_path)
    model = portrait.load_study(Path(path), SCHEMA, FIELDS)
    if (model['encoder_sha256'] != digest(encoder_path)
            or model['portrait_sha256'] != digest(portrait.WEIGHTS)
            or (model['ridge'], model['stability']) not in GRID
            or any(type(model['validation'][key]) not in (float, int)
                   or not -100 < model['validation'][key] < 0
                   for key in ('single_training_mean_delta_upper', 'training_mean_delta_upper'))
            or model['session_validated_in_studio'] is not True):
        raise ValueError('Incompatible v7 study')
    for key in ('contour_low', 'contour_high'):
        model[key] = guard._vector(model[key], 24)
    if np.any(model['contour_low'] <= 0) or np.any(model['contour_low'] > model['contour_high']):
        raise ValueError('Invalid contour support')
    return model, silhouette.load(encoder_path)
