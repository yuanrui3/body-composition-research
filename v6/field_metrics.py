"""Participant-level validation of the six-width photo pipeline. No row exports."""
import hashlib

import numpy as np

import fusion
import guard
import paired


def _profiles(rows, order):
    if len(rows) != len(order):
        raise ValueError('Mismatched profile count')
    return np.array([paired._profile({'photo': rows[i]}, 'photo') for i in order])


def _contrast(e, base):
    return dict(n=len(e), mae=float(abs(e).mean()), baseline_mae=float(abs(base).mean()),
                delta_mae=fusion.compare(e, base))


def external_baseline(targets, profiles):
    """Test the unchanged studio single-photo fit on an independent enrolled cohort.

    This intentionally measures transfer failure, including out-of-range cases.
    It is not a prediction API. Only metrics from sufficiently large groups leave.
    """
    if not len(targets):
        raise ValueError('Missing external cohort')
    y = np.array([fusion.number('reference_pct', v) for v in targets])
    x = _profiles(profiles, range(len(y)))
    use = np.isfinite(x).all(axis=1)
    report = dict(total=len(y), usable=int(use.sum()), source='Movement_NoFace, Tanita MC-980 BIA')
    if use.sum() < fusion.MIN_N:
        return dict(report, status='insufficient_coverage')
    m = guard._load(guard.WEIGHTS, 'photo', list(fusion.SHAPE), len(fusion.SHAPE))
    if m is None:
        raise ValueError('Missing studio photo model')
    x = x[use]
    p = fusion.apply(m, x)
    if not np.isfinite(p).all():
        raise ValueError('Invalid baseline')
    lo, hi = m['reference_range']
    ok = ((x >= m['low']) & (x <= m['high'])).all(axis=1) & (p >= lo) & (p <= hi)
    e = p - y[use]
    return dict(report, status='evaluated', all_usable=fusion.score(e),
                within_range_n=int(ok.sum()),
                within_range=fusion.score(e[ok]) if ok.sum() >= fusion.MIN_N else None)


def _shift(original, x, y, folds, usable):
    """Change only the held-out pixels. Keep each original studio training fold intact."""
    if not np.isfinite(original).all():
        raise ValueError('Expected a complete original studio arm')
    clean, clean_ok, _ = paired._held_out(original, y, folds)
    shifted = np.full(len(y), np.nan)
    ok = np.zeros(len(y), bool)
    for f in range(5):
        train, test = folds != f, (folds == f) & usable
        fit = fusion.fit(original[train], y[train], [])
        p = fusion.apply(fit, x[test])
        shifted[test] = p - y[test]
        ok[test] = (((x[test] >= fit['low']) & (x[test] <= fit['high'])).all(axis=1)
                    & (p >= y[train].min()) & (p <= y[train].max()))
    if not np.isfinite(shifted[usable]).all():
        raise ValueError('Invalid shifted prediction')
    common = ok & clean_ok
    return dict(**_contrast(shifted[usable], clean[usable]),
                mean_absolute_prediction_change=float(abs(shifted[usable] - clean[usable]).mean()),
                supported_n=int(ok.sum()), both_supported_n=int(common.sum()),
                both_supported=(_contrast(shifted[common], clean[common])
                                if common.sum() >= fusion.MIN_N else None))


def evaluate(ids, targets, profiles, *, original=None, single=None):
    """Fit only on training people with a usable photo. Preserve missing rows in coverage.

    The original arm is reserved for controlled changes to matched studio images.
    The single arm compares a single size with the new field measurement on common people.
    No trained model, participant keys, profiles or predictions leave this function.
    """
    if (not len(ids) or len(ids) != len(targets) or len(set(ids)) != len(ids)
            or any(not isinstance(k, str) or not k.strip() for k in ids)):
        raise ValueError('Expected one target and unique ID per participant')
    order = sorted(range(len(ids)), key=lambda i: hashlib.sha256(('paired3/'+ids[i]).encode()).digest())
    folds = np.arange(len(ids)) % 5
    x = _profiles(profiles, order)
    y = np.array([fusion.number('reference_pct', targets[i]) for i in order])
    use = np.isfinite(x).all(axis=1)
    counts = np.bincount(folds[use], minlength=5).tolist()
    report = dict(total=len(ids), usable=int(use.sum()), folds=counts, minimum_n=fusion.MIN_N)
    if use.sum() < fusion.MIN_N or not min(counts):
        return dict(report, status='insufficient_coverage')
    e, ok, rejected = paired._held_out(x[use], y[use], folds[use])
    mean, _, _ = paired._held_out(x[use, :0], y[use], folds[use])
    report.update(status='evaluated', cv=fusion.score(e), training_mean_mae=float(abs(mean).mean()),
                  delta_mae_vs_mean=fusion.compare(e, mean), supported_n=int(ok.sum()),
                  support_rejections=rejected,
                  supported_cv=fusion.score(e[ok]) if ok.sum() >= fusion.MIN_N else None)
    if original is not None:
        report['frozen_studio'] = _shift(_profiles(original, order), x, y, folds, use)
    if single is not None:
        first = _profiles(single, order)
        common = use & np.isfinite(first).all(axis=1)
        if common.sum() >= fusion.MIN_N and np.unique(folds[common]).size == 5:
            a, b = [paired._held_out(design[common], y[common], folds[common])[0]
                    for design in (x, first)]
            report['refit_vs_single'] = _contrast(a, b)
    return report
