"""Does measured side geometry improve the v10 full-frame session estimate?

Keep the v10 folds and support rules unchanged. Each outer training set uses
the four remaining participant folds for cross-fitted v10 residuals. A fit
excluding two folds can predict both in one call because sessions are scored
independently. Only the other fold contributes to the correction.
"""
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'v10'))
import trial10
from trial10 import extension, stats

SCHEMA = 'v12-side-on-v10-1'
PENALTY = .30
N_BANDS = 6
FOLDS = range(5)


def _baseline(trial, train, test):
    """Refit the complete front branch, including v10's inner v9 residuals."""
    if np.intersect1d(train, test).size:
        raise ValueError('Overlapping v10 folds')
    model = trial.models(train)['full']['both']
    output, bounds = trial.predict(train, test)
    predictions = {}
    for row in output['all']['full']:
        i = row['i']
        if i in predictions or i not in test:
            raise ValueError('Unexpected v10 prediction owner')
        predictions[i] = extension.apply(model, row['x'], row['baseline'], bounds)[0]
    return predictions, bounds


def _crossfit(trial, ids):
    """One mapping per outer fold, keyed by the eligible training adult."""
    inner = [dict() for _ in FOLDS]
    for a, b in combinations(FOLDS, 2):
        withheld = np.isin(ids % 5, [a, b])
        values, _ = _baseline(trial, ids[~withheld], ids[withheld])
        for i, value in values.items():
            destination = b if i % 5 == a else a
            if i % 5 not in (a, b) or i in inner[destination]:
                raise ValueError('Invalid inner assignment')
            inner[destination][i] = value
    return inner


def _fit(front, y, side, bounds):
    """Fit a ridge correction to one inner held-out residual per adult."""
    ids = np.array(sorted(front), dtype=int)
    if (len(ids) < extension.MIN_N or ids.min() < 0 or ids.max() >= len(y)
            or len(np.unique(ids)) != len(ids)):
        raise ValueError('Invalid side training cohort')
    x = side[ids]
    residual = y[ids]-np.array([front[i] for i in ids])
    if (x.shape != (len(ids), N_BANDS) or not np.isfinite(residual).all()
            or not ((x > 0) & (x < 1)).all() or np.any(x.std(0) < 1e-8)):
        raise ValueError('Invalid side profiles or residuals')
    mean, sd = x.mean(0), x.std(0)
    z = (x-mean)/sd
    coef = np.linalg.solve(z.T@z+PENALTY*len(ids)*np.eye(N_BANDS), z.T@residual)
    return dict(schema=SCHEMA, n=len(ids), research_only=True, field_validated=False,
                framing='full', penalty=PENALTY, reference_range=list(bounds),
                center=mean.tolist(), scale=sd.tolist(), coef=coef.tolist(),
                low=x.min(0).tolist(), high=x.max(0).tolist())


def apply(weights, side, baseline):
    """Return (candidate, used_side) for aggregate evaluation, without clipping.

    baseline must be a supported, unrounded full-frame v10 session score.
    side is the same adult's same-session median of the six height-normalized
    v11 near-side widths, or None if no side observation passed.
    """
    if (weights['schema'] != SCHEMA or weights['penalty'] != PENALTY
            or weights['framing'] != 'full' or weights['field_validated'] is not False
            or weights['research_only'] is not True or not extension.MIN_N <= weights['n'] <= 106
            or ('v10_sha256' in weights and weights['v10_sha256'] !=
                trial10.v9.digest(trial10.OUT/'weights.json'))):
        raise ValueError('Incompatible side correction')
    a = np.asarray([weights[k] for k in ('low','center','high','scale','coef')], float)
    if (a.shape != (5, N_BANDS) or not np.isfinite(a).all() or np.any(a[3] <= 0)
            or np.any(a[0] <= 0) or np.any(a[2] >= 1) or np.any(np.diff(a[:3], axis=0) <= 0)):
        raise ValueError('Invalid side weights')
    low, center, high, scale, coef = a
    lo, hi = weights['reference_range']
    if not 0 < lo < hi < 100 or not lo <= baseline <= hi:
        raise ValueError('Expected supported v10 score')
    if side is None:
        return baseline, False
    x = np.asarray(side, float)
    if x.shape != (N_BANDS,) or not np.isfinite(x).all():
        raise ValueError('Expected six finite side widths')
    if not ((x >= low) & (x <= high)).all():
        return baseline, False
    value = float(baseline+((x-center)/scale)@coef)
    return (value, True) if lo <= value <= hi else (baseline, False)


def _summary(front, candidate, y, sex):
    if front.keys() != candidate.keys():
        raise ValueError('Unmatched predictions')
    ids = np.array(sorted(front), dtype=int)
    before = np.array([front[i] for i in ids])-y[ids]
    after = np.array([candidate[i] for i in ids])-y[ids]
    out = {}
    for label, flag in stats.GROUPS:
        group = np.ones(len(y), bool) if flag is None else sex == flag
        use = group[ids]
        entry = out[label] = dict(n=int(use.sum()), total=int(group.sum()))
        if use.sum() >= stats.MIN_CELL:
            entry['scores'] = dict(front=stats.scores(before[use]), front_side=stats.scores(after[use]))
            entry['change'] = stats.change(abs(after[use])-abs(before[use]))
    return out


def _verify(front, y, sex):
    prior = json.loads((trial10.OUT/'study.json').read_text())
    if trial10.v9.digest(trial10.OUT/'weights.json') != prior['weights_sha256']:
        raise ValueError('v10 weights changed')
    expected = prior['full']['all']['supported']
    review = _summary(front, front, y, sex)
    for key, row in review.items():
        ref = expected[key]
        if row['n'] != ref['n'] or any(
                abs(v-ref['scores']['both'][metric]) > 1e-9
                for metric, v in row['scores']['front'].items()):
            raise ValueError('Full-frame v10 baseline failed to reproduce')
    return prior['weights_sha256']


def evaluate(rows, y, sex, side):
    """Use original paired3 order. Return aggregate results and a research fit."""
    y, sex, side = np.asarray(y, float), np.asarray(sex), np.asarray(side, float)
    if (y.shape != (106,) or not ((y > 0) & (y < 100)).all() or sex.shape != y.shape
            or not np.isin(sex, [0, 1]).all() or sex.sum() != 51
            or side.shape != (106, N_BANDS) or not ((side > 0) & (side < 1)).all()):
        raise ValueError('Expected matched studio adults and near-side profiles')
    trial = trial10.Trial(rows, y)
    ids = trial.s.ids
    front, held = {}, []
    for f in FOLDS:
        train = ids % 5 != f
        base, bounds = _baseline(trial, ids[train], ids[~train])
        held.append((base, bounds))
        front.update(base)
    digest = _verify(front, y, sex)
    print('Reproduced full-session v10 baseline, fitting side corrections', flush=True)
    inner = _crossfit(trial, ids)
    candidate, used = {}, {}
    for f, (base, bounds) in enumerate(held):
        model = _fit(inner[f], y, side, bounds)
        for i, score in base.items():
            candidate[i], supported = apply(model, side[i], score)
            if supported:
                used[i] = candidate[i]
    report = dict(schema=SCHEMA, v10_sha256=digest, v10_reproduced=True,
                  bootstrap=stats.N_RESAMPLES, penalty=PENALTY,
                  correction_training_counts=[len(subset) for subset in inner],
                  all_supported=_summary(front, candidate, y, sex),
                  side_used=_summary({i:front[i] for i in used}, used, y, sex))
    # The final v10 inference path uses the all-adult v8 joint reference bounds.
    bounds = json.loads((trial10.v9.V8/'joint_weights.json').read_text())['joint']['reference_range']
    final = _fit(front, y, side, bounds)
    final.update(v10_sha256=digest)
    return report, final
