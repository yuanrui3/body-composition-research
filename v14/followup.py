"""Independent split diagnostic for records, canonical shape and binned shape."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from . import study, stability
from v6 import fusion
from v10 import analysis10 as stats


def losses(x, y, folds):
    """Independent train-only implementation using the existing v6 fusion fit."""
    if len(np.unique(folds)) < 2 or folds.shape != y.shape or len(x) != len(y):
        raise ValueError('Expected separate adult folds')
    errors = np.full(len(y), np.nan)
    for f in np.unique(folds):
        test = folds == f
        m = fusion.fit(x[~test], y[~test], [])
        errors[test] = fusion.apply(m, x[test])-y[test]
    if not np.isfinite(errors).all():
        raise ValueError('Incomplete estimates')
    return abs(errors)


def check(designs, y, folds):
    rec = losses(designs['records'], y, folds)
    return {key: losses(x, y, folds)-rec for key, x in designs.items() if key != 'records'}


def hashed(keys, j):
    # Same ordering convention as v6.legacy5.evaluate.folds, sensitivity4 sequence.
    order = sorted(range(len(keys)), key=lambda i: sha256(f'sensitivity4/{j}/{keys[i]}'.encode()).digest())
    groups = np.empty(len(keys), int)
    groups[order] = np.arange(len(keys)) % 5
    return groups


def report(original, loo, draws, sex):
    out = {}
    for group, flag in stats.GROUPS:
        mask = np.ones(len(sex), bool) if flag is None else sex == flag
        row = out[group] = dict(n=int(mask.sum()))
        if mask.sum() < stats.MIN_CELL:
            continue
        for key in original:
            values = np.asarray([d[key][mask] for d in draws])
            per_split = values.mean(1)
            reference = float(original[key][mask].mean())
            row[key] = dict(original=reference, leave_one_out=stats.change(loo[key][mask]),
                            repeated=stats.change(values.mean(0)),
                            improved=int((per_split < -1e-9).sum()),
                            lower_than_original=int((per_split < reference).sum()),
                            split_p05_p50_p95=np.quantile(per_split, [.05, .5, .95]).tolist())
    if min(out[g]['n'] for g in ('women', 'men')) >= stats.MIN_CELL:
        gap = out['women_minus_men'] = {}
        for key in original:
            gap[key] = {}
            repeated = np.mean([d[key] for d in draws], axis=0)
            for method, values in [('repeated', repeated), ('leave_one_out', loo[key])]:
                w, m = values[sex == 1], values[sex == 0]
                samples = stats.bootstrap(w)-stats.bootstrap(m, seed=8129)
                gap[key][method] = stats.interval(w.mean()-m.mean(), samples)
    return out


def run(data, source, study_path=study.OUT/'study.json'):
    study.obs.validate(data)
    y, sex = study.ev.trial10.labels(source)
    raw = study.aligned_records(source, y, sex)
    keys = sorted(study.ev.trial10.capture.studio.cohort(source),
                  key=lambda k: sha256(('paired3/'+k).encode()).digest())
    inputs, _, _ = study.earlier.geometry(data, sex)
    designs = {}
    for name, kind in [('records', None), ('v14', 'canonical'), ('binned', 'binned')]:
        fields = list(fusion.META + (fusion.SHAPE if kind else ()))
        a = np.c_[raw, inputs[kind]] if kind else raw
        designs[name] = np.array([fusion.design(dict(zip(fields, row, strict=True)), fields) for row in a])
    previous = json.loads(study_path.read_text())
    ranks = np.arange(len(y))
    original = check(designs, y, ranks % 5)
    rng = np.random.default_rng(stability.SEED)
    replay = np.array([check(designs, y, rng.permutation(len(y)) % 5)['v14']
                       for _ in range(stability.REPEATS)])
    for group, flag in stats.GROUPS:
        mask = np.ones(len(y), bool) if flag is None else sex == flag
        first = previous['full'][group]['change']['v14_minus_records']['mean']
        values = replay[:, mask].mean(1)
        expected = previous['stability']['full'][group]
        if (abs(original['v14'][mask].mean()-first) > 1e-9 or
                abs(values.mean()-expected['mean']) > 1e-9 or
                int((values < -1e-9).sum()) != expected['improved']):
            raise ValueError('v6 fusion replay disagrees with direct fits')
    loo = check(designs, y, ranks)
    runs = [check(designs, y, hashed(keys, j)) for j in range(1000)]
    return dict(exploratory=True, baseline='records', metric='paired change in absolute error',
                adults=len(y), folds=5, repeats=len(runs), seed_prefix='sensitivity4/',
                full_reproduced=True, initial_repeats_reproduced=len(replay),
                full=report(original, loo, runs, sex))


if __name__ == '__main__':
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('--cache', type=Path)
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--out', type=Path, default=study.OUT)
    a = p.parse_args()
    rows = json.loads(a.cache.read_text()) if a.cache else study.obs.collect(a.source, a.jobs)
    output = run(rows, a.source, a.out/'study.json')
    study.earlier.write(a.out/'followup.json', output)
    print('Verified the original split and the 50 repeats with v6 fusion.')
