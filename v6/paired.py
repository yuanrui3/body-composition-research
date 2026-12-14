"""Participant-disjoint comparison of new torso profiles with the original studio fits.

Only aggregate statistics and new six-width models leave study(). Each input key is
one participant. Frame selection and cue aggregation must precede the label join.
"""
import hashlib

import numpy as np

import fusion


SCHEMA = 'torso-v6-1'
SOURCE = dict(cohort='Movement_NoFace', reference_method='Tanita MC-980 BIA')
PROFILES = ('photo', 'video', 'v5', 'v5_crop')
ARM = ('vein_score', 'muscle_score')
GROUPS = ('men', 'women')  # supplied Survey responses, in the workbook's 0/1 order


def _profile(row, key):
    if row.get(key) is None:
        return [np.nan] * len(fusion.SHAPE)
    x = np.asarray(row[key], float)
    if x.shape != (len(fusion.SHAPE),) or not np.isfinite(x).all() or x.min() <= 0:
        raise ValueError('Invalid six-band profile for ' + key)
    return x


def _inputs(data, rows, keys):
    observed = [rows.get(k, {}) for k in keys]
    y = np.array([fusion.number('reference_pct', data[k]['fat']) for k in keys])
    meta = [dict(zip(fusion.META, (d['age'], d['female'], d['h'], d['w'])))
            for d in map(data.get, keys)]
    blocks = dict(mean=np.empty((len(keys), 0)),
                  meta=np.array([fusion.design(r, list(fusion.META)) for r in meta]))
    for key in PROFILES:
        blocks[key] = np.array([_profile(r, key) for r in observed])
    for key in ARM:
        blocks[key] = np.array([[fusion.number(key, r[key]) if r.get(key) is not None
                                 else np.nan] for r in observed])
    return y, blocks


def _protocol(blocks):
    """Form named designs and prespecified contrasts before looking at errors."""
    designs, pairs = {}, []
    for prefix, base in (('', 'mean'), ('meta_', 'meta')):
        designs[base] = blocks[base]
        for profile in PROFILES:
            designs[prefix + profile] = np.column_stack((blocks[base], blocks[profile]))
        for mode in ('photo', 'video'):
            for other in (base, prefix + 'v5', prefix + 'v5_crop'):
                pairs.append((prefix + mode, other))
        video = prefix + 'video'
        pairs.append((video, prefix + 'photo'))
        for cues in ((ARM[0],), (ARM[1],), ARM):
            name = '+'.join((video, *cues))
            designs[name] = np.column_stack([designs[video], *(blocks[k] for k in cues)])
            pairs.append((name, video))
    return designs, pairs


def _held_out(x, y, folds):
    """Fit every transformation, reference bound and gate on training people only."""
    pred = np.empty_like(y, dtype=float)
    in_range = np.ones(len(y), bool)
    output_ok = np.ones(len(y), bool)
    for f in range(5):
        test = folds == f
        train = ~test
        if x.shape[1]:
            fit = fusion.fit(x[train], y[train], [])
            pred[test] = fusion.apply(fit, x[test])
            in_range[test] = ((x[test] >= fit['low']) & (x[test] <= fit['high'])).all(1)
        else:
            pred[test] = y[train].mean()
        output_ok[test] = (pred[test] >= y[train].min()) & (pred[test] <= y[train].max())
    if not np.isfinite(pred).all():
        raise ValueError('Non-finite held-out prediction')
    return pred - y, in_range & output_ok, dict(
        input_range=int((~in_range).sum()), output_range=int((in_range & ~output_ok).sum()))


def _coverage(mask, folds, sex):
    n = int(mask.sum())
    counts = np.bincount(folds[mask], minlength=5).tolist()
    return dict(n=n, folds=counts, by_recorded_sex={
        label: dict(n=int((mask & (sex == i)).sum()), matched=int((sex == i).sum()))
        for i, label in enumerate(GROUPS)
    }, status='evaluated' if n >= fusion.MIN_N and min(counts) else 'insufficient paired people')


def _summary(e, support, groups, sex):
    for i, label in enumerate(GROUPS):
        selected = sex == i
        retained = selected & support
        group = groups[label]
        group['supported_n'] = int(retained.sum())
        if selected.sum() >= 15:
            group['cv'] = fusion.score(e[selected])
        if retained.sum() >= 15:
            group['supported_cv'] = fusion.score(e[retained])
    return dict(cv=fusion.score(e), supported_n=int(support.sum()),
                supported_cv=fusion.score(e[support]) if support.any() else None)


def _contrast(a, b):
    return dict(candidate_error=fusion.score(a), baseline_error=fusion.score(b),
                delta_mae=fusion.compare(a, b))


def study(data, rows):
    """Use the full v5 cohort's fold assignment even if v6 or a cue abstains.

    data is legacy5.evaluate.cohort(source). rows maps matching keys to optional
    photo, video, v5, v5_crop profiles and optional scalar arm scores. A missing
    key or None means unavailable. Unmatched recordings cannot enter any fit.
    """
    if not data:
        raise ValueError('Empty reference cohort')
    keys = sorted(data, key=lambda k: hashlib.sha256(('paired3/' + k).encode()).digest())
    folds = np.arange(len(keys)) % 5
    y, blocks = _inputs(data, rows, keys)
    sex = blocks['meta'][:, 0]
    designs, pairs = _protocol(blocks)
    valid = {k: np.isfinite(x).all(1) for k, x in designs.items()}
    coverage = _coverage(valid['mean'], folds, sex)
    coverage.update(matched=len(data), matched_with_row=len(data.keys() & rows.keys()),
                    available={k: int(np.isfinite(blocks[k]).all(1).sum()) for k in (*PROFILES, *ARM)})
    report = dict(SOURCE, coverage=coverage, models={}, comparisons={},
                  face_ratio=dict(n=0, status='unavailable', reason='Studio faces obscured'),
                  protocol=dict(folds='SHA256 paired3/ + participant key, sorted once on all matched adults, rank modulo 5',
                                ridge_penalty_per_person=.03, min_n=fusion.MIN_N,
                                bootstrap_replicates=fusion.REPS,
                                interval='Paired fixed held-out errors, no refitting or multiplicity correction',
                                units='BIA percentage points, candidate minus baseline',
                                support='Within training design and predicted reference ranges, inclusive'))
    weights = dict(SOURCE, schema=SCHEMA, research_only=True, models={})
    # Standalone fits use every eligible person for that model. A paired
    # comparison below may have fewer people, so refit BOTH sides there.
    for mode in PROFILES:
        for prefix in ('', 'meta_'):
            name = prefix + mode
            mask = valid[name]
            rec = report['models'][name] = _coverage(mask, folds, sex)
            if rec['status'] != 'evaluated':
                continue
            x, target = designs[name][mask], y[mask]
            e, accepted, rejected = _held_out(x, target, folds[mask])
            rec.update(_summary(e, accepted, rec['by_recorded_sex'], sex[mask]))
            rec['support_rejections'] = rejected
            if mode in ('video', 'photo'):
                fields = list((fusion.META if prefix else ()) + fusion.SHAPE)
                weights['models'][name] = dict(
                    fusion.fit(x, target, fields), kind=mode, cv=rec['cv'],
                    reference_range=[float(target.min()), float(target.max())])

    for candidate, baseline in pairs:
        mask = valid[candidate] & valid[baseline]
        rec = report['comparisons'][candidate + ' vs ' + baseline] = _coverage(mask, folds, sex)
        rec.update(candidate=candidate, baseline=baseline)
        if rec['status'] != 'evaluated':
            continue
        a, sa, _ = _held_out(designs[candidate][mask], y[mask], folds[mask])
        b, sb, _ = _held_out(designs[baseline][mask], y[mask], folds[mask])
        rec.update(_contrast(a, b))
        common = sa & sb
        rec['supported_common'] = dict(n=int(common.sum()), candidate_n=int(sa.sum()),
                                       baseline_n=int(sb.sum()))
        if common.any():
            rec['supported_common'].update(_contrast(a[common], b[common]))
    return report, weights
