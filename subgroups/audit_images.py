"""Post-hoc subgroup diagnostics on the v9 studies. Only aggregates leave memory."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
V9 = HERE.parent/'v9'
sys.path.insert(0, str(V9))
import region_study as studio
import gait_control as gait

ARMS = {'intercept': (), 'age': (0,), 'sex': (1,), 'age_sex': (0, 1),
        'waist': (2,), 'waist_hip': (2, 3), 'age_sex_waist': (0, 1, 2),
        'age_sex_waist_hip': (0, 1, 2, 3)}
MIN_CELL = 15


def validate_meta(meta):
    if (meta.ndim != 2 or meta.shape[1] != 4 or not np.isfinite(meta).all()
            or np.any(meta[:, 2:] <= 0)
            or not np.all((18 <= meta[:, 0]) & (meta[:, 0] <= 120))
            or not np.isin(meta[:, 1], [0, 1]).all()):
        raise ValueError('Expected adult age, recorded sex and positive size ratios')


def corrected(meta, train, residual, test, prediction):
    """Predict the BIA minus model residual using training-only out-of-fold scores."""
    if (np.intersect1d(train, test).size or len(np.unique(train)) != len(train)
            or len(np.unique(test)) != len(test) or residual.shape != train.shape
            or prediction.ndim != 2 or len(prediction) != len(test)):
        raise ValueError('Need one disjoint record per adult')
    out = {'original': prediction}
    for name, fields in ARMS.items():
        x = np.column_stack([np.ones(len(meta)), meta[:, fields]])
        coef, _, rank, _ = np.linalg.lstsq(x[train], residual, rcond=None)
        if rank < x.shape[1]:
            raise ValueError('Insufficient variation in training records')
        out[name] = prediction + (x[test] @ coef)[:, None]
    return out


def studio_data(rows, y, source):
    data = studio.experiment.studio.cohort(source)
    order = sorted(data, key=lambda k: sha256(('paired3/'+k).encode()).digest())
    meta = np.array([[r['age'], r['female'], r['waist']/r['h'], r['hip']/r['h']]
                     for r in (data[k] for k in order)], float)
    validate_meta(meta)
    if len(meta) != 106 or not np.array_equal(y, [data[k]['fat'] for k in order]):
        raise ValueError('Studio reference mismatch')
    trial = studio.Trial(rows, y)
    ids = trial.study.ids
    batches = {k: [] for k in studio.sets.KINDS}

    def run(train, test):
        fit, weights = trial.fit(train)
        return trial.predict(fit, test, weights)[0]

    def unpack(records, kind):
        selected = [r for r in records if r['kind'] == kind]
        return np.array([r['i'] for r in selected]), np.array([r['learned'] for r in selected])

    for f in range(5):
        train = ids[ids % 5 != f]
        outer = run(train, ids[ids % 5 == f])
        inner = []
        # Refit the complete pipeline including v8 and v9 calibration inside each split.
        for j in range(4):
            hold = np.arange(len(train)) % 4 == j
            inner.extend(run(train[~hold], train[hold]))
        for kind, batch in batches.items():
            i, p = unpack(inner, kind)
            k, q = unpack(outer, kind)
            batch.append((k, corrected(meta, i, y[i]-p, k, q[:, None])))
        print('Studio fold', f+1, flush=True)
    reference = json.loads((V9/'results/study.json').read_text())
    for kind, batch in batches.items():
        expected = reference[kind]['session']['all']
        yield kind, meta, y, batch, (18, 25, 41), expected['n'], expected['models']['learned']


def gait_data(clips):
    path = gait.ROOT/'patients_measures.csv'
    gait.checked_digest(path, gait.TABLE_SHA)
    labels, groups = gait.participants(path)
    keys = [k for k, v in labels.items() if v is not None and 0 < v < 100]
    with path.open(encoding='utf-8-sig', newline='') as stream:
        records = {r['ID'].strip(): r for r in csv.DictReader(stream)}
    def values(k):
        age, h, w, hip = [float(records[k][field].strip().replace(',', '.'))
                          for field in ('Age', 'Height', 'WaistC', 'HipC')]
        return [age, 1-groups[k], w/h, hip/h]
    meta = np.array([values(k) for k in keys], float)
    validate_meta(meta)
    y = np.array([labels[k] for k in keys])
    reference = json.loads((V9/'results/gait_control.json').read_text())
    if len(keys) != reference['adult_valid_bia']:
        raise ValueError('Unexpected gait cohort')
    arm = 'complete_plus_opposite_lower'
    for speed in gait.SPEEDS:
        ids = np.array([i for i, k in enumerate(keys)
                        if all((speed, c, d) in clips.get(k, {}) for c in ('WoJ', 'WJ') for d in ('1', '2'))])
        x = np.stack([[clips[keys[i]][speed, 'WoJ', d] for d in ('1', '2')] for i in ids])
        z = gait.profiles(x, x)[arm]
        folds = gait.folds([keys[i] for i in ids])
        p = gait.predict(z, z, y[ids], folds)
        batch = []
        for f in range(5):
            use = folds != f
            tr, te = ids[use], ids[~use]
            inner = gait.folds([keys[i] for i in tr])
            q = gait.predict(z[use], z[use], y[tr], inner)
            batch.append((te, corrected(meta, tr, y[tr]-q.mean(1), te, p[~use])))
        expected = reference['by_speed'][speed]
        yield speed, meta, y, batch, (19, 35, 50, 65), expected['n'], expected['scores'][arm]


def interval(values):
    """Percentile bootstrap conditional on fitted scores, one scalar per adult."""
    rng = np.random.default_rng(96042)
    draws = rng.choice(values, (4000, len(values))).mean(1)
    return dict(mean=float(values.mean()), ci95=np.quantile(draws, [.025, .975]).tolist())


def slopes(values, meta, *, interaction=False):
    """HC3 for descriptive age trend conditional on sex, with an optional interaction."""
    age, sex = meta[:, :2].T
    decade = (age-age.mean())/10
    x = np.column_stack([np.ones(len(age)), decade, sex])
    names = ['intercept', 'per_decade', 'female_minus_male']
    if interaction:
        x = np.column_stack([x, decade*sex])
        names.append('female_minus_male_per_decade')
    inv = np.linalg.solve(x.T @ x, x.T)
    coef = inv @ values
    leverage = (x*inv.T).sum(1)
    if np.any(leverage >= 1-1e-10):
        raise ValueError('Insufficient support for age model')
    se = np.linalg.norm(inv*((values-x@coef)/(1-leverage)), axis=1)
    radius = t.ppf(.975, len(values)-len(names))*se
    return {key: dict(mean=float(coef[i]), ci95=[float(coef[i]-radius[i]), float(coef[i]+radius[i])])
            for i, key in enumerate(names) if i > 0}


def contrasts(values, female):
    a, b = values[female], values[~female]
    rng = np.random.default_rng(96043)
    draws = rng.choice(a, (4000, len(a))).mean(1)-rng.choice(b, (4000, len(b))).mean(1)
    return dict(mean=float(a.mean()-b.mean()), ci95=np.quantile(draws, [.025, .975]).tolist())


def losses(prediction, y):
    err = prediction-y[:, None]
    return err.mean(1), np.abs(err).mean(1)


def score_overlap(score, bias, female):
    """Compare signed errors at a common mix of score bands, using no reference for matching."""
    band = np.floor(score/5)
    cells = []
    for k in np.unique(band):
        a, b = [(band == k) & (female == s) for s in (True, False)]
        if min(a.sum(), b.sum()) >= 3:
            cells.append((a, b))
    n1, n0 = [sum(int(cell[i].sum()) for cell in cells) for i in (0, 1)]
    out = dict(female=n1, male=n0, bands=len(cells))
    if min(n1, n0) < MIN_CELL:
        return out
    w = np.array([a.sum()*b.sum()/(a.sum()+b.sum()) for a, b in cells])
    w /= w.sum()
    for name, x in [('score_gap', score), ('bias_gap', bias)]:
        out[name] = float(w @ [x[a].mean()-x[b].mean() for a, b in cells])
    return out


def summarize(name, meta, y, batch, edges, expected_n, expected):
    validate_meta(meta)
    idx = np.concatenate([i for i, pred in batch])
    pred = {k: np.vstack([p[k] for i, p in batch]) for k in ('original', *ARMS)}
    if (len(idx) != expected_n or len(np.unique(idx)) != expected_n or
            len(y) != len(meta) or not np.all(np.isfinite(y)) or
            not all(np.isfinite(v).all() for v in pred.values())):
        raise ValueError('Inconsistent held-out cohort')
    target = y[idx]
    base = pred['original']
    bias, mae = losses(base, target)
    if max(abs(mae.mean()-expected['mae']), abs(bias.mean()-expected['bias'])) > 1e-9:
        raise ValueError('Could not reproduce original v9 results for '+name)
    age, sex = meta[:, :2].T
    female = sex[idx] == 1
    if min(age) < edges[0] or max(age) >= edges[-1]:
        raise ValueError('Unclassified age')
    bins = {f'{a}-{b-1}': (age >= a) & (age < b) for a, b in zip(edges[:-1], edges[1:])}
    groups = {'all': np.ones(len(meta), bool), 'female': sex == 1, 'male': sex == 0, **bins}
    for k, mask in bins.items():
        for s in ['female', 'male']:
            groups[k+'_'+s] = groups[s] & mask
    report = {}
    for key, use in groups.items():
        keep = use[idx]
        row = report[key] = dict(eligible=int(use.sum()), scored=int(keep.sum()))
        if keep.sum() >= MIN_CELL:
            row.update(bias=interval(bias[keep]), mae=interval(mae[keep]),
                       bia=float(target[keep].mean()), prediction=float(base[keep].mean()))
    effects = {}
    for key, v in [('bias', bias), ('mae', mae)]:
        effects[key] = dict(raw_gap=contrasts(v, female), adjusted=slopes(v, meta[idx]),
                            age_sex_interaction=slopes(v, meta[idx], interaction=True)['female_minus_male_per_decade'])
    effects['bia_gap'] = contrasts(target, female)
    effects['prediction_gap'] = contrasts(base.mean(1), female)
    effects['comparable_scores'] = score_overlap(base.mean(1), bias, female)
    adjustments = {}
    for k, p in pred.items():
        if k == 'original':
            continue
        e, loss = losses(p, target)
        adjustments[k] = dict(mae=float(loss.mean()), paired_mae_change=interval(loss-mae),
                              female_bias=float(e[female].mean()), male_bias=float(e[~female].mean()),
                              bias_gap=contrasts(e, female), mae_gap=contrasts(loss, female),
                              female_mae_change=interval((loss-mae)[female]),
                              male_mae_change=interval((loss-mae)[~female]),
                              female_mae=float(loss[female].mean()), male_mae=float(loss[~female].mean()),
                              improved=int((loss < mae-1e-9).sum()), worsened=int((loss > mae+1e-9).sum()))
    for k in ['waist', 'age_sex_waist']:
        extra = k+'_hip'
        change = losses(pred[extra], target)[1]-losses(pred[k], target)[1]
        adjustments[extra]['paired_hip_increment'] = interval(change)
    for k in ['sex', 'age_sex', 'age_sex_waist']:
        ref = {'sex': 'intercept', 'age_sex': 'sex', 'age_sex_waist': 'age_sex'}[k]
        change = losses(pred[k], target)[1]-losses(pred[ref], target)[1]
        adjustments[k]['paired_change_vs_'+ref] = interval(change)
    return dict(groups=report, contrasts=effects, residual_experiments=adjustments)


def save(studies, out):
    evidence = {s[0]: summarize(*s) for s in studies}
    if set(evidence) != {'crop', 'full', 'UGS', 'FGS'}:
        raise ValueError('Incomplete set of checks')
    report = dict(schema='v9-aggregate-audit-1', reference='Tanita BIA', units='percentage points',
                  signed='prediction minus reference', bootstrap_replicates=4000, min_cell=MIN_CELL,
                  race_ethnicity='unavailable', studies=evidence)
    out.mkdir(exist_ok=True, parents=True)
    (out/'results.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--out', type=Path, default=HERE)
    args = parser.parse_args()
    studies = list(studio_data(*studio.acquire.dataset(args.source, args.jobs), args.source))
    _, clips, _, _ = gait.read(gait.ROOT, args.jobs)
    save(studies+list(gait_data(clips)), args.out)
