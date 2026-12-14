"""Compare measurements on independent views within held-out studio recordings."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np

import field_study
import fusion
import media
import portrait
import studio
from extract import extract

ANCHORS = ('shoulder_joints', *portrait.ANCHORS)


def record(item):
    pose = field_study.detector()
    views, seen = [], set()
    sampled = 0
    for i, rgb in enumerate(media.frames(item[1])):
        sampled += 1
        if rgb.shape != (540, 960, 3):
            raise ValueError('Invalid recording dimensions')
        primary = portrait.observe(rgb, pose)
        if 'multiple_people' in primary['reasons']:
            raise ValueError('Ambiguous recording')
        if not primary['accepted']:
            continue
        digest = sha256(rgb).digest()
        if digest in seen:
            continue
        seen.add(digest)
        views.append(dict(index=i, quality=primary['quality'], original=primary['widths'],
                          full=portrait.measure(rgb, pose, primary),
                          crop=portrait.measure(rgb[84:404, 360:600], pose)))
    views.sort(key=lambda v: -v['quality'])
    if not views:
        raise ValueError('Lost original reference view')
    # Native-resolution stress test. Never admit this alternate decoding to training.
    native = field_study.native_portrait(item[1], views[0]['index'])
    return dict(sampled=sampled, views=views, native=portrait.measure(native, pose),
                shadow=portrait.measure(field_study.shade(native), pose))


def collect(source, cache, jobs):
    data = studio.cohort(source)
    items = sorted(field_study.matched(source, cache),
                   key=lambda row: sha256(('paired3/'+row[0]).encode()).digest())
    y = np.array([fusion.number('reference_pct', data[row[0]]['fat']) for row in items])
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, row in enumerate(pool.map(record, items), 1):
            rows.append(row)
            if i % 10 == 0:
                print('Measured', i, 'of', len(items), 'adults', flush=True)
    return rows, y


def summarize(indices, people, preds, supported, targets, *, repeats):
    """A participant has one vote, including when they supply many pairs."""
    use = []
    for i in np.unique(people[indices]):
        selected = np.flatnonzero(indices & (people == i))
        if len(selected) >= (2 if repeats else 1):
            use.append(selected)
    result = dict(n=len(use), views=sum(map(len, use)))
    if len(use) < fusion.MIN_N:
        return result
    person = np.array([people[ix[0]] for ix in use])
    y = targets[person]
    thirds = np.searchsorted(np.quantile(y, [1/3, 2/3]), y)
    result.update(folds=np.bincount(person % 5, minlength=5).tolist(),
                  reference_sd=float(y.std(ddof=1)), models={}, comparisons={})
    if repeats:
        result['pairs'] = sum(len(a)*(len(a)-1)//2 for a in use)
    losses, gaps = {}, {}
    for name, pred in preds.items():
        arrays = [pred[ix] for ix in use]
        losses[name] = np.array([abs(a-b).mean() for a, b in zip(arrays, y)])
        means = np.array([a.mean() for a in arrays])
        errors = means-y
        r = dict(mae=float(losses[name].mean()), bias=float(errors.mean()),
                 person_mean_sd=float(means.std(ddof=1)),
                 supported_views=int(sum(supported[name][a].sum() for a in use)),
                 bias_by_reference_third={label: float(errors[thirds==j].mean())
                    for j, label in enumerate(('low', 'mid', 'high')) if (thirds==j).sum() >= 15})
        if repeats:
            diffs = []
            for a in arrays:
                left, right = np.triu_indices(len(a), 1)
                diffs.append(abs(a[left]-a[right]))
            gaps[name] = np.array([d.mean() for d in diffs])
            r.update(gap=float(gaps[name].mean()),
                     within_one_pp=float(np.mean([(d <= portrait.CLOSE_PP).mean() for d in diffs])))
        else:
            r['p90'] = float(np.quantile(abs(errors), .90))
        result['models'][name] = r
    for name in preds:
        if name == 'portrait':
            continue
        delta = losses['portrait']-losses[name]
        comparison = dict(delta_mae=fusion.interval(delta), improved=int((delta < -1e-10).sum()),
                          worsened=int((delta > 1e-10).sum()))
        if repeats:
            comparison['delta_gap'] = fusion.interval(gaps['portrait']-gaps[name])
        result['comparisons'][name] = comparison
    return result


def fit(x, y, people, weights, penalty=.03):
    """Scale, fit and estimate ranges using only supplied training adults."""
    if (not len(x) or x.ndim != 2 or people.shape != weights.shape or len(people) != len(x)
            or not np.isfinite(x).all() or not np.isfinite(weights).all()
            or np.any(weights <= 0) or not np.isfinite(penalty) or penalty <= 0):
        raise ValueError('Invalid training data')
    unique, index = np.unique(people, return_inverse=True)
    if len(unique) < 2 or unique.min() < 0 or unique.max() >= len(y) or people.dtype.kind not in 'iu':
        raise ValueError('Invalid participant index')
    # Extra crops and frames can change the within-person distribution but
    # can never increase the person's influence on the training objective.
    w = weights / np.bincount(index, weights=weights)[index] / len(unique)
    center = w @ x
    scale = np.sqrt(w @ (x-center)**2)
    scale[scale < 1e-10] = 1
    z = (x-center)/scale
    intercept = y[unique].mean()
    coef = np.linalg.solve((z.T*w) @ z + penalty*np.eye(z.shape[1]),
                           (z.T*w) @ (y[people]-intercept))
    return dict(n=len(unique), views=len(x), intercept=float(intercept),
                center=center.tolist(), scale=scale.tolist(), coef=coef.tolist(),
                low=x.min(0).tolist(), high=x.max(0).tolist(),
                reference_range=[float(y[unique].min()), float(y[unique].max())])


def samples(rows):
    """An accepted scale is part of one image. A crop stays with its source frame."""
    for i, r in enumerate(rows):
        for j, view in enumerate(r['views']):
            for condition in ('full', 'crop'):
                yield i, condition, j==0, view[condition]
        for condition in ('native', 'shadow'):
            yield i, condition, True, r[condition]


def original_models(raw, y, training):
    """Rebuild both existing models from the original single-size measurements."""
    import multiview
    groups = [raw[i] for i in np.flatnonzero(training)]
    targets = y[training]
    model = fusion.fit(np.stack([g[0] for g in groups]), targets, list(fusion.SHAPE))
    model['reference_range'] = [float(targets.min()), float(targets.max())]
    return dict(photo=model, consistency=multiview.fit(groups, targets))


def score(model, x):
    pred = fusion.apply(model, x)
    if not np.isfinite(pred).all():
        raise ValueError('Nonfinite held-out output')
    lo, hi = model['reference_range']
    supported = (((x >= model['low']) & (x <= model['high'])).all(1)
                 & (pred >= lo) & (pred <= hi))
    return pred, supported


def by_condition(kind, top, people, preds, supported, y):
    result = {}
    for name in ('full', 'crop', 'native', 'shadow'):
        for repeat in ([False, True] if name in ('full','crop') else [False]):
            index = (kind==name) & (True if repeat else top)
            label = name+('_repeated' if repeat else '_selected')
            def report(mask):
                return summarize(mask, people, preds, supported, y, repeats=repeat)
            same = index & supported['photo'] & supported['portrait']
            result[label] = dict(accepted=report(index), common_support=report(same))
    return result


def close_pairs(people, predictions, targets):
    """Descriptive check conditional on close pairs, one vote per adult."""
    losses, both_missed = [], []
    pairs = misses = 0
    for i in np.unique(people):
        p = predictions[people == i]
        a, b = np.triu_indices(len(p), 1)
        close = abs(p[a] - p[b]) <= portrait.CLOSE_PP
        if not close.any():
            continue
        e1 = p[a[close]] - targets[i]
        e2 = p[b[close]] - targets[i]
        far = (abs(e1) >= 5) & (abs(e2) >= 5)
        pairs += len(far)
        misses += int(far.sum())
        both_missed.append(far.mean())
        losses.append(abs((e1 + e2) / 2).mean())
    out = dict(people=len(losses), pairs=pairs, tolerance_pp=portrait.CLOSE_PP)
    if len(losses) >= fusion.MIN_N:
        out.update(pair_average_mae=float(np.mean(losses)), both_missed_by_five_count=misses,
                   both_missed_by_five_fraction=fusion.interval(np.array(both_missed)))
    return out


def choose(x, y, people, quality):
    """Inner sensitivity check, without access to any outer validation person.

    Compare the seven nonempty subsets of the three anchors. Try uniform
    weights and exp(16 * technical score) weights within participant.
    """
    ids, owner = np.unique(people, return_inverse=True)
    fold = owner % 4
    groups = [np.flatnonzero(owner == i) for i in range(len(ids))]
    pairs = []
    for ix in groups:
        if len(ix) >= 2:
            left, right = np.triu_indices(len(ix), 1)
            pairs.append((ix[left], ix[right]))
    best = (float('inf'), None)
    for bits in range(1, 8):
        cols = (bits & (1 << (np.arange(x.shape[1]) // 6))) > 0
        for power in (0, 16):
            weights = np.exp(power*(quality-1))
            pred = np.empty(len(x))
            for i in range(4):
                train = fold != i
                m = fit(x[train][:, cols], y, people[train], weights[train])
                pred[~train] = fusion.apply(m, x[~train][:, cols])
            error = abs(pred-y[people])
            mae = np.mean([error[g].mean() for g in groups])
            gap = np.mean([abs(pred[a]-pred[b]).mean() for a,b in pairs]) if pairs else 0.
            cost = mae + .25*gap
            if cost < best[0]:
                best = cost, (cols, power)
    return best[1]


def evaluate(rows, targets):
    """Rows are in the original SHA-256 participant order, before rejections."""
    import multiview
    import paired
    if len(rows) < fusion.MIN_N or len(rows) != len(targets):
        raise ValueError('Insufficient matched people')
    y = np.array([fusion.number('reference_pct', v) for v in targets])
    raw = [multiview.matrix([v['original'] for v in row['views']]) for row in rows]
    entries = []
    for i, condition, selected, r in samples(rows):
        x = portrait.measurements(r)
        if x is not None:
            q = float(np.median([s['q'] for s in r['scales']]))
            entries.append((i, condition, selected, x, q))
    if not entries:
        raise ValueError('No accepted observations')
    people, kind, top, x, quality = map(np.array, zip(*entries))
    trainable = np.isin(kind, ('full', 'crop'))
    if len(np.unique(people[trainable])) < fusion.MIN_N:
        raise ValueError('Too few eligible participants')
    folds = np.arange(len(y)) % 5
    names = ('mean','photo','consistency','shoulder_refit','three_anchors','portrait')
    pred = {k: np.full(len(x), np.nan) for k in names}
    valid = {k: np.zeros(len(x), bool) for k in names}
    baseline = np.full(len(y), np.nan)
    choices = []
    uniform = np.ones(len(x))
    for f in range(5):
        train_ids = folds != f
        train = train_ids[people] & trainable
        test = ~train_ids[people]
        old = original_models(raw, y, train_ids)
        baseline[~train_ids] = fusion.apply(old['photo'], np.stack([g[0] for g in raw])[~train_ids])
        for key, m in old.items():
            pred[key][test], valid[key][test] = score(m, x[test, :6])
        pred['mean'][test] = y[train_ids].mean()
        valid['mean'][test] = True
        cols, power = choose(x[train], y, people[train], quality[train])
        choices.append(dict(anchors=[a for a,k in zip(ANCHORS, cols[::6]) if k],
                            quality_power=power))
        for key, features, weights in [('three_anchors', x, uniform), ('shoulder_refit', x[:, :6], uniform),
                                       ('portrait', x[:, cols], np.exp(power*(quality-1)))]:
            m = fit(features[train], y, people[train], weights[train])
            pred[key][test], valid[key][test] = score(m, features[test])
    if any(not np.isfinite(p).all() for p in pred.values()):
        raise ValueError('Missing out-of-fold results')

    results = by_condition(kind, top, people, pred, valid, y)
    agreement = {}
    for name in ('full', 'crop'):
        keep = (kind == name) & valid['portrait']
        agreement[name] = close_pairs(people[keep], pred['portrait'][keep], y)
    coverage = {}
    for name in ('full','crop','native','shadow'):
        observed = [r for _,condition,_,r in samples(rows) if condition == name]
        coverage[name] = dict(considered=len(observed), five_size_pass=sum(r['accepted'] for r in observed),
                              usable=int((kind == name).sum()),
                              participants=len(np.unique(people[kind==name])))
    report = dict(**paired.SOURCE, participants=len(y), folds=np.bincount(folds).tolist(),
                  sampled=sum(r['sampled'] for r in rows), distinct_frames=sum(map(len, raw)),
                  original_best_mae=float(abs(baseline-y).mean()), coverage=coverage,
                  selected_in_inner_folds=choices, results=results, supported_close_pairs=agreement,
                  protocol=dict(
                      units='BIA percentage points. Bias is prediction minus BIA. MAE is mean absolute error.',
                      split='Original paired3/ participant order modulo five, before frame exclusions.',
                      selected='Best original technical score before resizes or crops. No fallback.',
                      repeated='Equal weight to people with at least two frames per condition. All pairs.',
                      primary='Inner-fold selection, equal total weight per adult, ridge penalty 0.03.',
                      nested='Four inner folds select anchor subset and quality weighting by MAE plus 0.25 times mean gap across full and cropped inputs, including same-frame variants in training selection.',
                      comparison='Each arm gets the same eligible images. Common support requires the old photo and new portrait models to pass input and prediction bounds.',
                      intervals='4000 bootstrap resamples of participant-level held-out differences. No refitting.',
                      scope='Studio recordings and controlled crops. No independent phone photo validation.'))
    cols, power = choose(x[trainable], y, people[trainable], quality[trainable])
    if power or not np.array_equal(np.flatnonzero(cols), np.arange(6, 18)):
        raise ValueError('Selected design differs from the installed two-anchor feature schema')
    model = fit(x[trainable][:, cols], y, people[trainable], uniform[trainable])
    crop = results['crop_selected']['accepted']
    if (crop['n'] < fusion.MIN_N or min(crop['folds']) == 0
            or crop['comparisons']['mean']['delta_mae']['ci95'][1] >= 0):
        raise ValueError('Insufficient support over the training mean on selected crops')
    checks = crop['models']
    cv = dict(n=crop['n'], mae_pp=checks['portrait']['mae'], p90_pp=checks['portrait']['p90'],
              training_mean_mae_pp=checks['mean']['mae'])
    model.update(paired.SOURCE, research_only=True, field_validated=False, validation=cv,
                 fields=list(portrait.FIELDS), schema=portrait.SCHEMA)
    return report, model


def save(folder, rows, targets):
    report, model = evaluate(rows, targets)
    if ((report['participants'], report['sampled'], report['distinct_frames']) != (106, 3476, 922)
            or abs(report['original_best_mae']-3.7287540115) > .005):
        raise ValueError('Original single-frame study did not reproduce')
    folder.mkdir(parents=True, exist_ok=True)
    for name, obj in [('portrait_study', report), ('portrait_weights', model)]:
        (folder/(name+'.json')).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    try:
        with TemporaryDirectory() as folder:
            cache = Path(folder)
            extract(args.source/'Movement_NoFace.rar', cache/'movies')
            observations = collect(args.source, cache, args.jobs)
        save(args.out, *observations)
    except (OSError, ValueError, subprocess.SubprocessError, cv2.error, RuntimeError):
        parser.exit(2, 'Portrait study failed. Check the source data, installed detector and output directory.\n')
