"""Propagate held-out BodyM ratio errors through NHANES regressions, offline."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from subgroup_nhanes import audit
from v8 import bodym

DRAWS, SEED = 2_000, 11031
BINS = {'waist': [.45, .50, .55], 'shape': [.80, .85, .90]}
SEX = ('All', 'Male', 'Female')


def read_nhanes(folder):
    """Use the existing checksum-verified cohort. Attach hip only to the last wave."""
    test, age, sex, h, kg, waist, y, _, st, psu, _, _, eligible = audit.read(folder)
    demo, bmx, dxx = [audit.fetch(name + '_J', folder) for name in ('DEMO', 'BMX', 'DXX')]
    rows = []
    for key, scan in sorted(dxx.items()):
        d = demo[key]
        if not 18 <= int(d['RIDAGEYR']) <= 59 or d['RIAGENDR'] not in ('1', '2'):
            continue
        measures = [bmx.get(key, {}).get(k) for k in ('BMXHT', 'BMXWT', 'BMXWAIST')]
        if (scan['DXAEXSTS'] != '1' or not audit.positive(scan['DXDTOPF'])
                or not all(map(audit.positive, measures))):
            continue
        hip = bmx[key]['BMXHIP']
        rows.append([d['RIDAGEYR'], int(d['RIAGENDR'])-1, *measures, scan['DXDTOPF'],
                     d['SDMVSTRA'], d['SDMVPSU'], hip if audit.positive(hip) else np.nan])
    arr = np.asarray(rows, float)
    if not np.array_equal(arr[:, :-1], np.c_[age[test], sex[test], h[test], kg[test],
                                               waist[test], y[test], st, psu]):
        raise ValueError('NHANES row mismatch')
    return (test, age, sex, h, kg, waist, y, st, psu, arr[:, -1], len(eligible))


@dataclass
class Effect:
    # Each prediction is affine in additive waist/height and hip/height errors.
    error: np.ndarray
    gradient: np.ndarray


def model(x, y, fold, waist_ratio=None, hip_ratio=None, waist_cm=None, by=None):
    """Fit once per training partition and return linear responses on excluded rows."""
    n, dim = x.shape
    if by is None:
        by = np.zeros(n, int)
    raw, grad = np.full(n, np.nan), np.zeros((n, 2))
    for k in np.unique(fold[fold >= 0]):
        for group in np.unique(by):
            train = (fold != k) & (by == group)
            valid = (fold == k) & (by == group)
            if not train.any() or not valid.any():
                raise ValueError('Missing fold or group')
            m, sd = x[train].mean(0), x[train].std(0)
            if (sd <= 0).any():
                raise ValueError('Degenerate input')
            z, base = (x[train]-m)/sd, y[train].mean()
            beta = np.linalg.solve(z.T@z + .03*len(z)*np.eye(dim), z.T@(y[train]-base))/sd
            raw[valid] = base+(x[valid]-m)@beta-y[valid]
            if waist_ratio is not None:
                grad[valid, 0] = beta[waist_ratio]
            if hip_ratio is not None:
                grad[valid, 1] = beta[hip_ratio]
            if waist_cm is not None:
                grad[valid, 0] += x[valid, 0]*beta[waist_cm]  # column zero is height in cm
    test = fold >= 0
    if not np.isfinite(raw[test]).all() or not np.isfinite(grad).all():
        raise ValueError('Invalid output')
    return Effect(raw[test], grad[test])


@dataclass
class Outcome:
    target: np.ndarray  # expected measure per NHANES respondent
    source: np.ndarray  # influence vector per BodyM subject and reporting domain

    def __sub__(self, other):
        return Outcome(self.target-other.target, self.source-other.source)


class Panel:
    def __init__(self, sex, strata, psu, ratios, scores):
        self.domains = np.stack([np.ones_like(sex, bool), sex == 0, sex == 1])
        self.design = audit.Design(strata, psu)
        self.ratios = ratios
        self.scores = scores

    def summary(self, value):
        # Independent sources. Linearized design variance plus variance of
        # BodyM subject means. The latter is zero for the clean comparison.
        out = {}
        for i, (label, domain) in enumerate(zip(SEX, self.domains)):
            mean = value.target[domain].mean()
            influence = domain*(value.target-mean)/domain.sum()
            units = self.design.units
            df = int(((units[:, domain] == 1).any(1) & (units[:, domain] == -1).any(1)).sum())
            var = np.sum((units@influence)**2) + np.sum(value.source[:, i]**2)
            d = t.ppf(.975, df)*np.sqrt(var)
            out[label] = dict(mean=float(mean), ci95=[float(mean-d), float(mean+d)])
        return out


def nhanes_panels(folder):
    test, age, sex, h, kg, waist, y, st, psu, hip, total = read_nhanes(folder)
    fold = test.astype(int)-1  # -1 = train only
    bmi, ratio = kg/(h*.01)**2, waist/h
    hw = np.c_[h, kg, bmi, bmi**2]
    size = np.c_[hw, waist, ratio]
    full = np.c_[size, age, np.maximum(age-30, 0), np.maximum(age-45, 0)]
    temporal = dict(
        mean=Effect(y[~test].mean()-y[test], np.zeros((test.sum(), 2))),
        waist=model(ratio[:, None], y, fold, waist_ratio=0),
        height_weight=model(hw, y, fold),
        size=model(size, y, fold, waist_ratio=5, waist_cm=4),
        size_age_sex=model(full, y, fold, waist_ratio=5, waist_cm=4, by=sex))
    ref = audit.models(test, age, sex, h, kg, waist, y)
    for key in ('size', 'size_age_sex'):
        np.testing.assert_allclose(temporal[key].error, ref[key], atol=1e-10, rtol=0)
    primary = Panel(sex[test], st, psu, ratio[test, None], temporal)
    ok = np.isfinite(hip)
    ratios = np.c_[ratio[test][ok], hip[ok]/h[test][ok]]
    # Every participant of each survey stratum is in the same held-out fold.
    folds = np.unique(st[ok], return_inverse=True)[1].ravel() % 5
    target = y[test][ok]
    secondary = Panel(sex[test][ok], st[ok], psu[ok], ratios, dict(
        waist=model(ratios[:, :1], target, folds, waist_ratio=0),
        waist_hip=model(ratios, target, folds, waist_ratio=0, hip_ratio=1)))
    info = dict(train_2011_16=int((~test).sum()), offered_2017_18=total,
                retained_2017_18=int(test.sum()), with_hip=int(ok.sum()),
                hip_fold_counts=np.bincount(folds).tolist())
    return info, dict(temporal=primary, hip_cv=secondary)


def upper_fit(train):
    """Change only the number of width inputs in the v8 ridge comparator."""
    m, z, y, w = bodym._prepare(train)
    z = z[:, :8]
    beta = np.linalg.solve((z.T*w)@z + .01*np.eye(8), (z.T*w)@y)
    # Retain the 24-column encoder interface. Omitted channels have zero weight.
    return dict(m, kind='ridge', penalty=.01, coef=np.pad(beta, ((0, 16), (0, 0))))


@dataclass
class Source:
    counts: np.ndarray
    ratios: np.ndarray
    errors: dict

    def __post_init__(self):
        if ((self.counts < 1).any() or self.ratios.shape != (len(self.counts), 2)
                or not np.isfinite(self.ratios).all() or (self.ratios <= 0).any()):
            raise ValueError('Bad BodyM groups')
        self.starts = np.r_[0, np.cumsum(self.counts)[:-1]]
        self.weights = np.repeat(1/self.counts, self.counts)
        for e in self.errors.values():
            if e.shape != (len(self.weights), 2) or not np.isfinite(e).all():
                raise ValueError('Malformed ratio perturbations')

    def reduce(self, value):
        return np.add.reduceat(value, self.starts, axis=0) / self.counts[:, None]


def sources(path, jobs):
    """The held-out splits share one original subject key and are never pooled."""
    train, train_info, ids, pixels = bodym.read_split(path, 'train', jobs)
    predictors = dict(upper8=upper_fit(train), all24=bodym.fit(train, .01, linear=True),
                      shared=bodym.load())
    prior = json.loads((bodym.WEIGHTS.parent/'bodym_study.json').read_text())
    for split in ('testB', 'testA'):
        groups, info, _, _ = bodym.read_split(path, split, jobs, ids, pixels)
        counts = np.asarray([len(x) for x, _ in groups])
        truth = np.stack([y[:2] for _, y in groups])
        features = np.concatenate([x for x, _ in groups])
        errors = {k: bodym.encode(m, features)[:, :2]-np.repeat(truth, counts, axis=0)
                  for k, m in predictors.items()}
        source = Source(counts, truth, errors)
        errors['pooled'] = np.repeat(source.reduce(errors['shared']), counts, axis=0)
        info['training_people'] = train_info['people']
        info['multiple_fronts'] = int((counts > 1).sum())
        info['errors'] = {}
        for name, e in errors.items():
            mae = source.reduce(abs(e)).mean(0)
            cov = np.cov(e.T, aweights=source.weights)
            info['errors'][name] = dict(mae=mae.tolist(), bias=source.reduce(e).mean(0).tolist(),
                                        correlation=float(cov[0, 1]/np.sqrt(cov[0, 0]*cov[1, 1])))
            if name in ('shared', 'all24'):
                historical = prior[split]['mae']['shared' if name == 'shared' else 'ridge']
                np.testing.assert_allclose(mae, [historical[k] for k in bodym.FIELDS[:2]],
                                           rtol=0, atol=1e-10)
        yield split, source, info


def strata(ratios, condition):
    if condition is None:
        return np.zeros(len(ratios), int)
    value = ratios[:, 0] / ratios[:, 1] if condition == 'shape' else ratios[:, 0]
    return np.searchsorted(BINS[condition], value, side='right')


def integrate(panel, source, value, condition=None):
    """Exact two-sample expectation. Conditional distributions use fixed bins."""
    if value.shape != (len(panel.ratios), source.counts.sum()):
        raise ValueError('Unexpected number of respondents or masks')
    src = strata(source.ratios, condition)
    tgt = strata(panel.ratios, condition)
    target = np.zeros(len(tgt))
    influence = np.zeros((len(src), len(panel.domains)))
    for j in np.unique(tgt):
        ppl, rows = src == j, tgt == j
        if ppl.sum() < 2:
            raise ValueError('Too few donors for this condition')
        cols = np.repeat(ppl, source.counts)
        # Equal total mass per person, then equal mass to that person's masks.
        block = value[np.ix_(rows, cols)] if condition else value
        target[rows] = block@(source.weights[cols]/ppl.sum())
        for i, domain in enumerate(panel.domains):
            sel = domain[rows]
            if not sel.any():
                continue
            means = block[sel].mean(0)
            n = ppl.sum()
            starts = np.r_[0, np.cumsum(source.counts[ppl])[:-1]]
            means = np.add.reduceat(means, starts)/source.counts[ppl]
            influence[ppl, i] = sel.sum()/domain.sum()*(means-means.mean())/np.sqrt(n*(n-1))
    return Outcome(target, influence)


def simulate(effect, source, perturbation, iterations=DRAWS):
    """Independent person then frame draws. Both dimensions use the same frame."""
    rng = np.random.default_rng(SEED)
    values = []
    for start in range(0, iterations, 50):
        people = rng.integers(len(source.counts), size=(min(50, iterations-start), len(effect.error)))
        masks = source.starts[people] + rng.integers(source.counts[people])
        shift = np.sum(perturbation[masks]*effect.gradient, axis=-1)
        values.extend(np.abs(effect.error + shift).mean(axis=1))
    return dict(draws=iterations, seed=SEED, mae=float(np.mean(values)),
                assignment_sd=float(np.std(values, ddof=1)),
                assignment_range95=np.quantile(values, [.025, .975]).tolist())


def evaluate(panel, source, *, condition=None):
    data, losses = {}, {}
    for name, effect in panel.scores.items():
        losses[name], data[name] = {}, {}
        mae = Outcome(abs(effect.error), np.zeros((len(source.counts), 3)))
        bias = Outcome(effect.error, np.zeros_like(mae.source))
        losses[name]['clean'] = mae
        data[name]['clean'] = dict(mae=panel.summary(mae), bias=panel.summary(bias))
        if not effect.gradient.any():
            continue
        for method, err in source.errors.items():
            if condition == 'waist' and method != 'shared':
                continue
            if (panel.ratios.min(0) + err.min(0)[:panel.ratios.shape[1]] <= 0).any():
                raise ValueError('Perturbation produced a nonpositive ratio')
            matrix = effect.error[:, None] + effect.gradient@err.T
            noisy = integrate(panel, source, np.abs(matrix), condition)
            signed = integrate(panel, source, matrix, condition)
            losses[name][method] = noisy
            result = dict(mae=panel.summary(noisy), bias=panel.summary(signed),
                          change_from_clean=panel.summary(noisy-mae))
            if method == 'shared' and not condition and name in ('size', 'waist_hip'):
                result['monte_carlo'] = simulate(effect, source, err)
            data[name][method] = result
    pairs = {}
    if 'waist_hip' in losses:
        pairs['hip_minus_waist'] = {k: panel.summary(v-losses['waist'][k])
                                    for k, v in losses['waist_hip'].items()}
    else:
        pairs['size_minus_no_waist'] = {k: panel.summary(v-losses['height_weight']['clean'])
                                        for k, v in losses['size'].items()}
    if condition != 'waist':
        for title, left, right in [('upper_minus_all', 'upper8', 'all24'),
                                    ('pooled_minus_single', 'pooled', 'shared')]:
            pairs[title] = {k: panel.summary(v[left]-v[right])
                            for k, v in losses.items() if left in v}
    ranges = source.ratios[:, :panel.ratios.shape[1]]
    outside = (panel.ratios < ranges.min(0)) | (panel.ratios > ranges.max(0))
    return dict(n=dict(zip(SEX, panel.domains.sum(1).tolist())), models=data,
                target_counts=np.bincount(strata(panel.ratios, condition)).tolist(),
                outside_source_ratio_range=int(outside.any(1).sum()), contrasts=pairs)


def run(root=ROOT/'samples', jobs=2):
    cv2.setNumThreads(1)
    nhanes, panels = nhanes_panels(root/'nhanes')
    report = dict(scope='Sensitivity to assumed ratio errors. No image/DXA pairs or device calibration.',
                  units='DXA errors in percentage points. BodyM errors in waist/height, hip/height order.',
                  nhanes=nhanes)
    for split, source, info in sources(root/'external'/'bodym', jobs):
        print(split, info['people'], 'eligible sources', flush=True)
        report[split] = dict(source=info, **{name: evaluate(panel, source)
                                            for name, panel in panels.items()})
        if split == 'testB':
            for key, edges in BINS.items():
                report['testB_by_'+key] = dict(
                    bin_edges=edges,
                    source_counts=np.bincount(strata(source.ratios, key)).tolist(),
                    **{name: evaluate(panel, source, condition=key) for name, panel in panels.items()
                       if key != 'shape' or name == 'hip_cv'})
    return report


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--samples', type=Path, default=ROOT/'samples')
    args.add_argument('--out', type=Path, default=HERE/'results.json')
    args.add_argument('--jobs', type=int, default=2, choices=[1, 2])
    opt = args.parse_args()
    report = run(opt.samples, opt.jobs)
    opt.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print('Complete. Primary change in MAE:',
          report['testB']['temporal']['models']['size']['shared']['change_from_clean']['All'])
