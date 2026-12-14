"""Transfer a studio silhouette regression to side-view walking masks, offline."""
import argparse
from dataclasses import dataclass
import os
from pathlib import Path

import numpy as np

if __package__:
    from .profile_extract import collect, gait
else:
    from profile_extract import collect, gait
import fusion
import studio
from evaluate import folds as studio_folds


@dataclass
class Cohort:
    x: np.ndarray
    y: np.ndarray
    women: np.ndarray
    folds: np.ndarray

    def __post_init__(self):
        n = len(self.y)
        if (self.x.shape != (n, 6) or self.y.shape != (n,) or self.women.shape != (n,)
                or self.women.dtype != bool or self.folds.shape != (n,)
                or not np.isfinite(self.x).all() or not np.all((0 < self.y) & (self.y < 100))
                or set(self.folds) != set(range(5))):
            raise ValueError('Invalid grouped profiles or reference data')


def groups(women):
    return dict(all=len(women), women=int(women.sum()), men=int((~women).sum()))


def source_panels(source, rows):
    refs = studio.cohort(source)
    if refs.keys() != rows.keys():
        raise ValueError('Mismatched studio recordings')
    folds = dict(zip(refs, studio_folds(list(refs)), strict=True))

    def make(keys, view):
        return Cohort(np.stack([rows[k][1][view] for k in keys]),
                      np.array([refs[k]['fat'] for k in keys]),
                      np.array([refs[k]['female'] == 1 for k in keys]),
                      np.array([folds[k] for k in keys]))

    side = [k for k, (_, views) in rows.items() if 'side' in views]
    repeated = [k for k in side if rows[k][0]['side'] >= 2]
    common = [k for k in side if 'front' in rows[k][1]]
    sets = {'side': make(side, 'side')}
    if len(repeated) >= gait.MIN_N:
        sets['two_or_more'] = make(repeated, 'side')
    if len(common) >= gait.MIN_N:
        sets['matched_side'] = make(common, 'side')
        sets['matched_front'] = make(common, 'front')
    return sets, dict(offered=groups(np.array([d['female'] == 1 for d in refs.values()])),
                      side=len(side), two_or_more=len(repeated), both_orientations=len(common))


def target_panel(labels, clips, sex, speed):
    eligible = [k for k, y in labels.items() if y is not None and 0 < y < 100]
    def both(k, coat):
        return all((speed, coat, d) in clips[k] for d in ('1', '2'))
    keys = [k for k in eligible if both(k, 'WoJ')]
    # Main analysis does not require a jacketed clip. Missing comparisons never
    # disqualify somebody from the main no-jacket test.
    def average(k, coat):
        a, b = [clips[k][speed, coat, d] for d in ('1', '2')]
        if np.array_equal(a, b):
            raise ValueError('Identical directional profiles')
        return .5*(a+b)
    plain = Cohort(np.stack([average(k, 'WoJ') for k in keys]),
                   np.array([labels[k] for k in keys]), np.array([sex[k] == 0 for k in keys]),
                   gait.folds(keys))
    paired = np.array([both(k, 'WJ') for k in keys])
    jacket = np.stack([average(k, 'WJ') for k in keys if both(k, 'WJ')])
    offered = groups(np.array([sex[k] == 0 for k in eligible]))
    if offered['all'] != 396:
        raise ValueError('Changed walking cohort')
    return plain, paired, jacket, offered


def frozen(source, x):
    """Only the source may supply training data, normalization and support."""
    if x.ndim != 2 or x.shape[1] != 6 or not np.isfinite(x).all():
        raise ValueError('Expected finite six-band profiles')
    predictions = {'studio_mean': np.full(len(x), source.y.mean())}
    support = {}
    for arm, n in [('torso', 3), ('torso_hip', 6)]:
        model = fusion.fit(source.x[:, :n], source.y, [])
        z = x[:, :n]
        p = predictions[arm] = fusion.apply(model, z)
        in_domain = np.all((model['low'] <= z) & (z <= model['high']), axis=1)
        support[arm] = in_domain & (source.y.min() <= p) & (p <= source.y.max())
    return predictions, support


def within(data):
    """Separate benchmark using local training folds from this same cohort."""
    def heldout(x):
        z = x[:, None]
        return gait.predict(z, z, data.y, data.folds)[:, 0]
    return dict(local_mean=heldout(np.ones((len(data.y), 1))),
                local_torso=heldout(data.x[:, :3]), local_torso_hip=heldout(data.x))


def shift(source, target, predictions):
    """Partition the mean error descriptively, without correcting predictions."""
    sd = source.x.std(0)
    if np.any(sd < 1e-9):
        raise ValueError('Expected variable profile bands in studio cohort')
    # An intercept and centering ensure mean prediction equals mean source
    # reference on the training profiles. Thus bias = model shift - label shift.
    return dict(width_mean_shift_in_source_sd=((target.x.mean(0)-source.x.mean(0))/sd).tolist(),
                reference_shift_pp=float(target.y.mean()-source.y.mean()),
                prediction_shift_pp={k: float(predictions[k].mean()-source.y.mean())
                                     for k in ('torso', 'torso_hip')})


PAIRS = [('torso', 'studio_mean'), ('torso_hip', 'studio_mean'), ('torso_hip', 'torso'),
         ('torso', 'local_torso'), ('torso_hip', 'local_torso_hip'),
         ('local_torso', 'local_mean'), ('local_torso_hip', 'local_mean'),
         ('local_torso_hip', 'local_torso')]


def report(y, predictions, pairs=PAIRS):
    if any(p.shape != y.shape or not np.isfinite(p).all() for p in predictions.values()):
        raise ValueError('Invalid predictions')
    if len(y) < gait.MIN_N:
        return dict(n=len(y))
    err = {k: p-y for k, p in predictions.items()}
    scores = {k: dict(mae=float(np.abs(e).mean()), bias=float(e.mean())) for k, e in err.items()}
    changes = {a+' minus '+b: gait.difference(abs(err[a]), abs(err[b]))
               for a, b in pairs if a in err and b in err}
    return dict(n=len(y), scores=scores, change=changes)


def by_group(data, predictions, use=None, pairs=PAIRS):
    if use is None:
        use = np.ones(len(data.y), bool)
    return {name: report(data.y[sel], {k: v[sel] for k, v in predictions.items()}, pairs)
            for name, sel in [('all', use), ('women', use & data.women), ('men', use & ~data.women)]}


def sensitivities(sets, data, paired, jacket):
    out = {}
    if 'two_or_more' in sets:
        pred, _ = frozen(sets['two_or_more'], data.x)
        out['two_or_more_side_frames'] = report(data.y, pred)
    if 'matched_front' in sets:
        side, _ = frozen(sets['matched_side'], data.x)
        front, _ = frozen(sets['matched_front'], data.x)
        pred = {**side, 'front_torso': front['torso'], 'front_torso_hip': front['torso_hip']}
        out['orientation'] = report(data.y, pred, [('torso', 'front_torso'),
                                                     ('torso_hip', 'front_torso_hip')])
    plain, _ = frozen(sets['side'], data.x[paired])
    coat, _ = frozen(sets['side'], jacket)
    pred = {**plain, 'jacket_torso': coat['torso'], 'jacket_torso_hip': coat['torso_hip']}
    out['clothing'] = report(data.y[paired], pred, [('jacket_torso', 'torso'),
                                                    ('jacket_torso_hip', 'torso_hip')])
    return out


def adjust(x, train_mean, data):
    """Compute target offsets from the other four folds, excluding each test fold."""
    centered, corrected = np.empty_like(x), np.empty_like(x)
    for fold in range(5):
        hold = data.folds == fold
        centered[hold] = x[hold] - x[~hold].mean() + train_mean
        corrected[hold] = x[hold] + (data.y[~hold]-x[~hold]).mean()
    return centered, corrected


def location_control(train, data, predictions):
    """Post-hoc diagnostic of a cohort-wide offset. No test-fold adaptation."""
    preds = predictions.copy()
    pairs = []
    for name in ('torso', 'torso_hip'):
        a, b = 'centered_'+name, 'intercept_'+name
        preds[a], preds[b] = adjust(predictions[name], train.y.mean(), data)
        pairs.extend([(a, name), (a, 'studio_mean'), (b, 'local_mean'), (b, 'local_'+name)])
    return by_group(data, preds, pairs=pairs)


def evaluate(source, rows, qc, labels, clips, walking_qc, sex):
    if gait.RIDGE != .03:
        raise ValueError('Unexpected ridge penalty')
    sets, counts = source_panels(source, rows)
    train = sets['side']
    if len(train.y) < gait.MIN_N:
        raise ValueError('Insufficient side profiles')
    out = dict(study='v11-side-silhouette-transfer-1', unit='BIA percentage points',
               bias='prediction minus reference', ridge_per_adult=gait.RIDGE,
               method='Studio fit transferred without target calibration',
               frozen_rgb_model_evaluated=False, bootstrap_samples=4000,
               studio=dict(qc=qc, coverage=counts, folds=np.bincount(train.folds).tolist(),
                           local_cv=by_group(train, within(train))),
               walking=dict(records=len(labels), qc=walking_qc))
    for speed in gait.SPEEDS:
        check = gait.evaluate(labels, clips, speed, sex)['historical']
        data, paired, jacket, offered = target_panel(labels, clips, sex, speed)
        predictions, support = frozen(train, data.x)
        predictions.update(within(data))
        common = support['torso'] & support['torso_hip']
        result = dict(offered=offered, retained=groups(data.women), v9_historical_check=check,
                      cohort_shift=shift(train, data, predictions),
                      local_folds=np.bincount(data.folds).tolist(),
                      within_source_ranges={k: groups(data.women[v]) for k, v in support.items()},
                      all_profiles=by_group(data, predictions),
                      common_support=by_group(data, predictions, common),
                      sensitivity=sensitivities(sets, data, paired, jacket),
                      posthoc_location=location_control(train, data, predictions))
        out['walking'][speed] = result
    return out


if __name__ == '__main__':
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source', type=Path, help='Directory with the studio archive and workbooks')
    cli.add_argument('--health', type=Path, default=gait.ROOT)
    cli.add_argument('--jobs', type=int, choices=(1, 2, 3), default=2)
    cli.add_argument('--out', type=Path, default=Path(__file__).with_name('results.json'))
    args = cli.parse_args()
    summary = evaluate(args.source, *collect(args.source, args.jobs), *gait.read(args.health, args.jobs))
    gait.save(summary, args.out)
