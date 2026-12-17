"""Sensitivity to repeat participant splits for the two direct records fits.

Each input row is one adult. The original v10 eligibility mask selects a
fixed evaluation subset only. Both models train on every adult outside the
held-out fold. The same adults recur across splits, so the observed spread
describes split sensitivity and cannot serve as a confidence interval.
"""
import numpy as np

from v6.legacy5.core import oof
from v10.analysis10 import GROUPS, MIN_CELL

SEED = 1401
REPEATS = 50
FOLDS = 5
PENALTY = .03


def _summarize(changes, sex, include):
    report = {}
    for name, flag in GROUPS:
        use = include if flag is None else include & (sex == flag)
        entry = report[name] = dict(n=int(use.sum()))
        if entry['n'] < MIN_CELL:
            continue
        # Each split contributes one mean across adults, regardless of fold size.
        values = changes[:, use].mean(axis=1)
        p05, median, p95 = np.quantile(values, [.05, .5, .95])
        improved = int((values < -1e-9).sum())
        entry.update(mean=float(values.mean()), median=float(median), p05=float(p05),
                     p95=float(p95), improved=improved,
                     fraction_improved=improved / len(values))
    return report


def run(records, shape, y, sex, supported):
    """Compare six added shape features to the supplied records design."""
    records, shape, y = (np.asarray(a, float) for a in (records, shape, y))
    sex, supported = np.asarray(sex), np.asarray(supported)
    if (y.ndim != 1 or len(y) < FOLDS or supported.dtype != bool
            or supported.shape != y.shape or sex.shape != y.shape
            or not np.isin(sex, [0, 1]).all() or records.ndim != 2
            or records.shape[0] != len(y) or not records.shape[1]
            or shape.shape != (len(y), 6)
            or not all(np.isfinite(x).all() for x in (records, shape, y))):
        raise ValueError('Expected one complete design, label and support flag per adult')

    joint = np.column_stack((records, shape))
    rng = np.random.default_rng(SEED)
    changes = np.empty((REPEATS, len(y)))
    for i in range(REPEATS):
        folds = rng.permutation(len(y)) % FOLDS
        baseline = oof(records, y, folds, alpha=PENALTY)
        candidate = oof(joint, y, folds, alpha=PENALTY)
        changes[i] = abs(candidate - y) - abs(baseline - y)
    if not np.isfinite(changes).all():
        raise ValueError('Nonfinite prediction in repeated fivefold evaluation')
    return dict(repeats=REPEATS, folds=FOLDS, seed=SEED, penalty=PENALTY,
                metric='MAE(3D + records) minus MAE(records) in percentage points',
                matched=_summarize(changes, sex, supported),
                full=_summarize(changes, sex, np.ones(len(y), bool)))


def resample_adults(sex, rng):
    """Resample original ranks within fold and sex. Copies never cross folds."""
    ids = np.arange(len(sex))
    sample = ids.copy()
    for f in range(FOLDS):
        for flag in (0, 1):
            chosen = ids[(ids % FOLDS == f) & (sex == flag)]
            sample[chosen] = rng.choice(chosen, size=len(chosen))
    return sample


def refits(records, shape, y, sex, supported, repeats=1000):
    """Stress test the direct contrast when both training and test adults vary."""
    joint = np.column_stack((records, shape))
    folds = np.arange(len(y)) % FOLDS
    rng = np.random.default_rng(1402)
    subsets = {'matched': supported, 'full': np.ones(len(y), bool)}
    draws = {(p, g): [] for p, use in subsets.items() for g, flag in GROUPS
             if (use.sum() if flag is None else (use & (sex == flag)).sum()) >= MIN_CELL}
    for _ in range(repeats):
        sample = resample_adults(sex, rng)
        target = y[sample]
        direct = oof(joint[sample], target, folds, alpha=PENALTY)
        baseline = oof(records[sample], target, folds, alpha=PENALTY)
        d = abs(direct-target)-abs(baseline-target)
        for panel, use in subsets.items():
            for group, flag in GROUPS:
                if (panel, group) in draws:
                    mask = use[sample] if flag is None else use[sample] & (sex[sample] == flag)
                    if mask.any():
                        draws[panel, group].append(d[mask].mean())
    out = dict(repeats=repeats, seed=1402, matched={}, full={})
    for (panel, group), x in draws.items():
        out[panel][group] = dict(draws=len(x), percentiles_2_5_50_97_5=np.quantile(x, [.025, .5, .975]).tolist())
    return out
