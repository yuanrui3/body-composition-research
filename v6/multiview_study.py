"""Compare repeatability and BIA accuracy across views of held-out adults."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import combinations
import json
from math import comb
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np

import anatomy
import fusion
import media
import multiview as mv
import paired
import studio
from extract import extract

_POSE = None
ROOT = Path(__file__).resolve().parent
SUBSETS = 4096
ARMS = ('best_fit', 'means_fit', 'frame_fit', 'consistent')
PENALTIES = (0., 1., mv.PENALTY)


def measure(item):
    """Read one clip. Never use outcomes, names or the portrait to select views."""
    global _POSE
    if _POSE is None:
        cv2.setNumThreads(1)
        _POSE = media.make_pose()
    _, path, _ = item
    profiles, seen = [], set()
    sampled = 0
    for i, rgb in enumerate(media.frames(path)):
        sampled += 1
        if rgb.shape != (540, 960, 3):
            raise ValueError('Unexpected source dimensions')
        view = anatomy.assess(media.observe(rgb, _POSE))
        if 'multiple_people' in view['reasons']:
            raise ValueError('Ambiguous study recording')
        if not view['accepted']:
            continue
        key = hashlib.sha256(rgb).digest()
        if key in seen:
            continue
        seen.add(key)
        # Same fixed 240 x 320 portrait as field_study. It replaces a frame
        # for the robustness check and never counts as another observation.
        crop = anatomy.assess(media.observe(rgb[84:404, 360:600], _POSE))
        profiles.append(dict(index=i, quality=view['quality'], widths=view['widths'],
                             portrait=crop.get('widths')))
    return dict(sampled=sampled, views=sorted(profiles, key=lambda r: -r['quality']))


def collect(source, cache, jobs):
    cohort = studio.cohort(source)
    items = [item for item in studio.listing(cache, source) if item[0] in cohort]
    if len(items) != 106 or len(cohort) != 106 or any(v['age'] < 18 for v in cohort.values()):
        raise ValueError('Unexpected matched recording index')
    rows = {}
    with ProcessPoolExecutor(jobs) as pool:
        for i, (item, row) in enumerate(zip(items, pool.map(measure, items)), 1):
            rows[item[0]] = row
            if i % 20 == 0:
                print('Measured', i, 'of', len(items), 'recordings', flush=True)
    return rows


def subsets(n, k, seed):
    """Uniform sets of k different views, identical across all models."""
    if comb(n, k) <= SUBSETS:
        return np.array(list(combinations(range(n), k)), dtype=int)
    rng = np.random.default_rng([2309, seed])
    return np.argsort(rng.random((SUBSETS, n)), axis=1)[:, :k]


def fit_arms(groups, y):
    """Fit once per training fold. Input count at test time never changes the fit."""
    best = fusion.fit(np.array([g[0] for g in groups]), y, list(fusion.SHAPE))
    return dict(zip(ARMS, [best, *(mv.fit(groups, y, p) for p in PENALTIES)]))


def pair_gap(p):
    i, j = np.triu_indices(len(p), 1)
    return float(abs(p[i] - p[j]).mean())


def score_person(x, y, models, seed):
    """Average absolute errors over subsets *within* a person before pooling people."""
    scores = np.column_stack([fusion.apply(models[name], x) for name in ARMS])
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite prediction')
    m = models['consistent']
    inside = mv.supported(m, x)
    inside_best = mv.supported(models['best_fit'], x)
    lo, hi = m['reference_range']
    by_count = {}
    for k in mv.COUNTS:
        if k > len(x):
            break
        ix = subsets(len(x), k, seed)
        average = scores[ix].mean(axis=1)
        e = average[:, -1] - y
        keep = inside[ix].all(axis=1) & (average[:, -1] >= lo) & (average[:, -1] <= hi)
        # x is already ranked by technical quality. No target-based frame choice.
        selected = scores[ix.min(axis=1), 0]
        best_ok = inside_best[ix.min(axis=1)] & (selected >= lo) & (selected <= hi)
        common = best_ok & keep
        by_count[k] = dict(
            **dict(zip(ARMS, np.abs(average-y).mean(axis=0))),
            bias=e.mean(), best_of_k=abs(selected-y).mean(),
            best_available=abs(scores[0, 0]-y), mean_only=abs(m['intercept']-y),
            support=keep.mean(), supported_mae=abs(e[keep]).mean() if keep.any() else np.nan,
            best_ok=best_ok.mean(), common=common.mean(),
            common_best=abs(selected[common]-y).mean() if common.any() else np.nan,
            common_album=abs(e[common]).mean() if common.any() else np.nan,
            subsets=len(ix), top_k=abs(scores[:k, -1].mean()-y))
    return scores, by_count


def contrast(a, b):
    return dict(n=len(a), delta_mae=fusion.interval(a-b),
                improved=int((a < b - 1e-10).sum()), worsened=int((a > b + 1e-10).sum()))


def summarize_count(outcomes, k):
    def col(which, name):
        return np.asarray([r[which][name] for r in outcomes], float)
    values = {name: col(k, name) for name in (*ARMS, 'best_of_k', 'best_available', 'mean_only', 'top_k')}
    error = values['consistent']
    passed = col(k, 'supported_mae')
    keep = np.isfinite(passed)
    album, best = col(k, 'common_album'), col(k, 'common_best')
    both = np.isfinite(album) & np.isfinite(best)
    joint = dict(mean_fraction=float(col(k, 'common').mean()), people=int(both.sum()))
    if both.sum() >= fusion.MIN_N:
        joint.update(consistent_mae=float(album[both].mean()), best_of_k_mae=float(best[both].mean()),
                     vs_best_of_k=contrast(album[both], best[both]))
    return dict(
        n=len(outcomes), subsets=int(col(k, 'subsets').sum()),
        mae={name: float(v.mean()) for name, v in values.items()},
        bias=float(col(k, 'bias').mean()),
        vs_one=contrast(error, col(1, 'consistent')),
        best_of_k_vs_one=contrast(values['best_of_k'], col(1, 'best_of_k')),
        vs_best_of_k=contrast(error, values['best_of_k']),
        vs_mean=contrast(error, values['mean_only']),
        common_support=joint, best_supported_fraction=float(col(k, 'best_ok').mean()),
        support=dict(mean_fraction=float(col(k, 'support').mean()), people=int(keep.sum()),
                     mae=float(passed[keep].mean()) if keep.sum() >= fusion.MIN_N else None))


def repeatability(predictions, y):
    """Each person with multiple views contributes one gap and one absolute loss."""
    use = [i for i, p in enumerate(predictions) if len(p) >= 2]
    if len(use) < fusion.MIN_N:
        return dict(n=len(use))
    report = dict(n=len(use), reference_sd=float(y[use].std(ddof=1)), models={}, contrasts={})
    bins = np.searchsorted(np.quantile(y[use], [1/3, 2/3]), y[use], side='left')
    gaps, errors = {}, {}
    for column, name in enumerate(ARMS):
        p = [predictions[i][:, column] for i in use]
        gaps[name] = np.array([pair_gap(a) for a in p])
        errors[name] = np.array([abs(a-y[i]).mean() for i, a in zip(use, p)])
        means = np.array([a.mean() for a in p])
        bias = {label: dict(n=int((bins == i).sum()), bias=float((means-y[use])[bins == i].mean()))
                for i, label in enumerate(('low', 'middle', 'high')) if (bins == i).sum() >= 15}
        report['models'][name] = dict(pair_gap=fusion.interval(gaps[name]),
                                      by_reference_third=bias,
                                      random_single_mae=float(errors[name].mean()),
                                      person_mean_mae=float(abs(means-y[use]).mean()),
                                      person_mean_sd=float(means.std(ddof=1)))
    for name in ARMS[:-1]:
        report['contrasts']['consistent_vs_'+name] = dict(
            gap_change=fusion.interval(gaps['consistent'] - gaps[name]),
            random_single_mae_change=fusion.interval(errors['consistent'] - errors[name]))
    return report


def stress(portraits, x, y, folds, fits):
    """Pair each usable portrait with its original frame. No extra training data."""
    pairs = []
    for i, row in enumerate(portraits):
        if len(row) != len(x[i]):
            raise ValueError('Portrait alignment changed')
        keep = np.array([p is not None for p in row])
        if not keep.any():
            continue
        model = fits[folds[i]]['consistent']
        original = fusion.apply(model, x[i][keep])
        cropped = fusion.apply(model, mv.matrix([p for p in row if p is not None]))
        pairs.append((i, original, cropped))
    counts = {k: sum(len(p) >= k for _, _, p in pairs) for k in mv.COUNTS}
    largest = max((k for k in counts if counts[k] >= fusion.MIN_N), default=0)
    out = dict(usable_views=sum(len(p) for _, _, p in pairs),
               eligible={str(k): n for k, n in counts.items()}, fixed_cohort={})
    for k in range(1, largest+1):
        losses = []
        for i, a, b in pairs:
            if len(a) >= largest:
                ix = subsets(len(a), k, i)
                losses.append([abs(p[ix].mean(1)-y[i]).mean() for p in (a, b)])
        original, changed = np.array(losses).T
        if k == 1:
            one = changed
        out['fixed_cohort'][str(k)] = dict(original_mae=float(original.mean()),
            portrait_mae=float(changed.mean()), vs_one_portrait=contrast(changed, one),
            vs_original=contrast(changed, original))
    return out


def study(ids, groups, targets, portraits=None):
    """Every held-out person's entire recording stays out of all training steps."""
    if (len(ids) != len(groups) or len(ids) != len(targets) or len(ids) < fusion.MIN_N
            or any(not isinstance(key, str) or not key.strip() for key in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError('Expected one group per matched adult')
    order = sorted(range(len(ids)), key=lambda i: hashlib.sha256(('paired3/'+ids[i]).encode()).digest())
    x = [mv.matrix(groups[i]) for i in order]
    y = np.array([fusion.number('reference_pct', targets[i]) for i in order])
    folds = np.arange(len(y)) % 5
    fits = [fit_arms([x[i] for i in np.flatnonzero(folds != f)], y[folds != f]) for f in range(5)]
    pred, outcomes = zip(*(score_person(g, y[i], fits[folds[i]], i) for i, g in enumerate(x)))
    coverage = {k: sum(k in r for r in outcomes) for k in mv.COUNTS}
    sizes = [k for k in mv.COUNTS if coverage[k] >= fusion.MIN_N
             and len({int(folds[i]) for i, r in enumerate(outcomes) if k in r}) == 5]
    fixed = [r for r in outcomes if max(sizes) in r]
    counts = {str(k): summarize_count([r for r in outcomes if k in r], k) for k in sizes}
    baseline = float(np.mean([o[1]['best_available'] for o in outcomes]))
    stats = dict(participants=len(y), folds=np.bincount(folds).tolist(),
                 usable_views=sum(map(len, x)), coverage={str(k): n for k, n in coverage.items()},
                 original_best_mae=baseline, repeatability=repeatability(pred, y),
                 all_eligible=counts, fixed_cohort={str(k): summarize_count(fixed, k) for k in sizes})
    if portraits is not None:
        stats['portrait_stress'] = stress([portraits[i] for i in order], x, y, folds, fits)
    return stats, x, y


def summarize(data, rows):
    if rows.keys() != data.keys() or len(data) != 106:
        raise ValueError('Mismatched participants')
    ids = list(data)
    y = [data[key]['fat'] for key in ids]
    groups = [[v['widths'] for v in rows[key]['views']] for key in ids]
    crops = [[v['portrait'] for v in rows[key]['views']] for key in ids]
    report, x, y = study(ids, groups, y, crops)
    evidence = json.loads((ROOT/'results/evidence.json').read_text())
    report['sampled'] = sum(r['sampled'] for r in rows.values())
    expected = evidence['video_coverage']['matched']
    if (report['sampled'] != expected['sampled'] or report['usable_views'] != expected['usable']
            or abs(report['original_best_mae'] - evidence['models']['photo']['cv']['mae']) > .005):
        raise ValueError('Original comparison did not reproduce')
    report.update(paired.SOURCE, protocol=dict(
        setting='Distinct usable frames per adult from one studio recording. No independent photo sessions.',
        units='BIA percentage points. Signed error is prediction minus reference.',
        folds='Five participant folds on all matched adults before any subset selection, paired3/',
        training='All accepted training views, equal total weight per person, ridge 0.03',
        models=dict(best_fit='Original ridge on highest-quality frame per person',
                    means_fit='Ridge on mean profile per person',
                    frame_fit='Equal-person average frame loss',
                    consistent='Average frame loss plus one within-person prediction variance'),
        sampling=f'All subsets or {SUBSETS} uniform draws when larger. Average absolute errors within adult first.',
        comparisons='Paired participant bootstrap of fixed held-out errors, 4000 replicates. Exploratory.',
        support='All input views and the predicted average within training-fold ranges.',
        portrait='Fixed 240 by 320 crop, same frames, held-out only. No mixing with originals.'))
    validation = {k: dict(n=v['n'], mae=v['mae']['consistent'])
                  for k, v in report['all_eligible'].items() if int(k) > 1
                  and v['support']['people'] >= fusion.MIN_N
                  and v['vs_mean']['delta_mae']['ci95'][1] < 0}
    weights = dict(mv.fit(x, y), **paired.SOURCE, schema=mv.SCHEMA,
                   research_only=True, validation=validation)
    return report, weights


def save(out, report, weights):
    out.mkdir(parents=True, exist_ok=True)
    for name, obj in [('multiview', report), ('multiview_weights', weights)]:
        (out/(name+'.json')).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        with TemporaryDirectory() as folder:
            cache = Path(folder)
            extract(args.source/'Movement_NoFace.rar', cache/'movies')
            rows = collect(args.source, cache, args.jobs)
        save(args.out, *summarize(studio.cohort(args.source), rows))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, cv2.error):
        parser.exit(2, 'Study failed. Check local sources, detector, decoder and output directory.\n')
