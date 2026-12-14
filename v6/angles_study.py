"""Paired tests of within-session calibration and visible lower outlines.

Only aggregate metrics and fitted coefficients are saved. Keep the original
paired participant split and use each recording as a single session.
"""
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

import angles
import field
import field_study
import fusion
import media
import paired
import portrait
import portrait_study
import studio
from extract import extract


def record(item):
    pose = field_study.detector()
    seen = set()
    frames = []
    for image in media.frames(item[1]):
        if image.shape != (540, 960, 3):
            raise ValueError('Invalid recording dimensions')
        current = {}
        frames.append(current)
        digest = sha256(image).digest()
        if digest in seen:
            continue
        seen.add(digest)
        for kind, rgb in [('full', image), ('crop', image[84:404, 360:600])]:
            sizes = field.sizes(rgb)
            first = media.observe(next(sizes), pose)
            if first.get('error') == 'multiple_people':
                raise ValueError('Ambiguous recording')
            # Skip back views and severe foreshortening before the resize checks.
            # The full frame must pass this screen before making a paired crop.
            if 'error' in first or first['joints'][11, 0]-first['joints'][12, 0] <= .265:
                break
            current[kind] = angles.extract([first]+[media.observe(view, pose) for view in sizes])
    return frames


def collect(source, cache, jobs):
    data = studio.cohort(source)
    items = sorted(field_study.matched(source, cache),
                   key=lambda row: sha256(('paired3/'+row[0]).encode()).digest())
    targets = np.array([fusion.number('reference_pct', data[row[0]]['fat']) for row in items])
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, row in enumerate(pool.map(record, items), 1):
            rows.append(row)
            if i % 10 == 0 or i == len(items):
                print('Measured', i, 'of', len(items), 'adults', flush=True)
    return rows, targets


def predictions(x, people, y, trainable):
    """Cross-fit all calculations, including the standardization and support limits."""
    available = np.isfinite(x).all(1)
    trainable = trainable & available

    def fit(mask):
        return portrait_study.fit(x[mask], y, people[mask], np.ones(mask.sum()))

    values = np.full(len(x), np.nan)
    valid = np.zeros(len(x), bool)
    base = values.copy()
    models = []
    for fold in range(5):
        train = trainable & (people % 5 != fold)
        test = available & (people % 5 == fold)
        model = fit(train)
        models.append(model)
        values[test], valid[test] = portrait_study.score(model, x[test])
        base[test] = model['intercept']
    if not np.isfinite(values[available]).all():
        raise ValueError('Incomplete held-out predictions')
    return values, valid, base, models, fit(trainable)


def summarize(records, reference):
    """Each row holds the average loss of one adult. Never bootstrap individual frames."""
    out = dict(n=len(records), trials=sum(n for _, n, _ in records))
    if len(records) < fusion.MIN_N:
        return out
    ids = np.array([i for i, _, _ in records])
    if len(set(ids)) != len(ids):
        raise ValueError('Repeated participant')
    out['folds'] = np.bincount(ids % 5, minlength=5).tolist()
    data = {name: np.array([row[name] for _, _, row in records])
            for name in records[0][2]}
    out['mean'] = {name: float(a.mean()) for name, a in data.items()}
    out['compared_with'] = reference
    out['paired_change'] = {name: fusion.interval(a-data[reference])
                            for name, a in data.items() if name.endswith('_mae') and name != reference}
    if 'shared_gap' in data:
        out['change_in_gap'] = fusion.interval(data['shared_gap']-data['gap'])
    return out


def lower_check(mask, people, lower, base, y):
    records = []
    for i in np.unique(people[mask]):
        use = mask & (people == i)
        e = lower[use]-y[i]
        records.append((i, len(e), dict(lower_mae=abs(e).mean(), mean_mae=abs(base[use]-y[i]).mean(),
                                        bias=e.mean())))
    result = summarize(records, 'mean_mae')
    if len(records) >= fusion.MIN_N:
        result['p90_person_mae'] = float(np.quantile([r[2]['lower_mae'] for r in records], .9))
    return result


def shared_scale(features):
    """Impose a shared apparent shoulder-to-torso ratio on a batch of pairs."""
    raw = features.copy()
    scale = np.median(raw[:, :, :6]/raw[:, :, 6:], axis=2).mean(1)
    raw[:, :, 6:] = raw[:, :, :6]/scale[:, None, None]
    return raw


def sessions(mask, people, x, values, quality, models, y):
    """One framing at a time. Compare all distinct pairs and entire visits."""
    pooled, pairs, shared = [], [], []
    for i in np.unique(people[mask]):
        ix = np.flatnonzero(mask & (people == i))
        if len(ix) < 2:
            continue
        p = values[ix]
        pooled.append((i, len(p), dict(single_mae=abs(p-y[i]).mean(), pool_mae=abs(p.mean()-y[i]),
                                        best_mae=abs(p[quality[ix].argmax()]-y[i]), bias=p.mean()-y[i])))
        a, b = np.triu_indices(len(ix), 1)
        indices = np.stack([ix[a], ix[b]], axis=1)
        raw = values[indices]
        best = raw[np.arange(len(a)), quality[indices].argmax(1)]
        losses = dict(single_mae=abs(raw-y[i]).mean(1), best_mae=abs(best-y[i]),
                      pool_mae=abs(raw.mean(1)-y[i]), gap=np.ptp(raw, axis=1))
        pairs.append((i, len(raw), {k: v.mean() for k, v in losses.items()}))
        adjusted = shared_scale(x[indices])
        pred, valid = portrait_study.score(models[i % 5], adjusted.reshape(-1, len(portrait.FIELDS)))
        supported = valid.reshape(-1, 2).all(1)
        if not supported.any():
            continue
        corrected = pred.reshape(-1, 2)
        losses.update(shared_pool_mae=abs(corrected.mean(1)-y[i]),
                      shared_single_mae=abs(corrected-y[i]).mean(1), shared_gap=np.ptp(corrected, axis=1))
        shared.append((i, int(supported.sum()), {k: v[supported].mean() for k, v in losses.items()}))
    all_views = summarize(pooled, 'single_mae')
    if len(pooled) >= fusion.MIN_N:
        reference = np.array([y[i] for i, _, _ in pooled])
        group = np.searchsorted(np.quantile(reference, [1/3, 2/3]), reference)
        bias = np.array([r['bias'] for _, _, r in pooled])
        all_views['pooled_bias_by_reference_third'] = {
            label: float(bias[group == j].mean()) for j, label in enumerate(('low', 'mid', 'high'))
            if (group == j).sum() >= 15}
        all_views['pool_minus_best_mae'] = fusion.interval(
            np.array([r['pool_mae']-r['best_mae'] for _, _, r in pooled]))
    return dict(all_views=all_views, pairs=summarize(pairs, 'single_mae'),
                close_pairs=portrait_study.close_pairs(people[mask], values[mask], y),
                shared_scale=summarize(shared, 'pool_mae'))


def transfer_trials(frames, people, kinds, anchor_mask, target_mask, full, lower, y):
    """Learn a relative offset on other dual-supported captures of this adult.

    Never use the target frame, its crop or the adult's label to choose anchors.
    Generate predictions first and score against the held-out label at the end.
    """
    records = []
    for i in np.unique(people[target_mask]):
        trials = []
        for t in np.flatnonzero(target_mask & (people == i)):
            take = (anchor_mask & (people == i) & (kinds == kinds[t]) & (frames != frames[t]))
            if not take.any():
                continue
            anchor = full[take].mean()
            offset = (full[take]-lower[take]).mean()
            trials.append([lower[t], anchor, (full[take].sum()+lower[t])/(take.sum()+1),
                           lower[t]+offset])
        if trials:
            loss = abs(np.array(trials)-y[i]).mean(0)
            records.append((i, len(trials), dict(zip(
                ('target_mae', 'anchor_mae', 'pool_mae', 'offset_mae'), loss))))
    return summarize(records, 'anchor_mae')


def evaluate(rows, y):
    flat = [(i, j, kind, frame['full']['primary'], r) for i, frames in enumerate(rows)
            for j, frame in enumerate(frames) for kind, r in frame.items()]
    people, frame, kind, primary, entries = zip(*flat)
    people, frame, kind, primary = map(np.asarray, (people, frame, kind, primary))
    n_frames = sum(map(len, rows))
    original_count = int((primary & (kind == 'full')).sum())
    if (len(y), len(rows), n_frames, original_count) != (106, 106, 3476, 922):
        raise ValueError('Unexpected participant or frame count')
    x = np.array([v['original'] or [np.nan]*len(portrait.FIELDS) for v in entries])
    z = np.array([v['lower'] or [np.nan]*len(angles.FIELDS) for v in entries])
    quality = np.array([v['quality'] for v in entries])
    p, p_ok, _, models, refit = predictions(x, people, y, primary)
    installed = portrait.load(portrait.WEIGHTS)
    for key in refit:
        if not np.allclose(refit[key], installed[key], atol=1e-9, rtol=0):
            raise ValueError('Portrait weights did not reproduce')
    lower, ok, baseline, _, fit = predictions(z, people, y, np.ones(len(people), bool))
    missing = ~np.isfinite(x).all(1)
    flags = {flag: np.array([flag in v['original_reasons'] for v in entries])
             for flag in sorted(angles.POSE_FLAGS)}
    tests = dict(before_bounds=np.isfinite(lower), supported=ok, full=ok & (kind == 'full'),
                 crop=ok & (kind == 'crop'), missing_portrait=ok & missing,
                 **{name: ok & m for name, m in flags.items()})
    check = {k: lower_check(m, people, lower, baseline, y) for k, m in tests.items()}
    transfer = {label: transfer_trials(frame, people, kind, p_ok & ok, target, p, lower, y)
                for label, target in [('hidden_portrait', ok), ('missing_portrait', ok & missing)]}
    repeated = {name: sessions((kind == name) & p_ok, people, x, p, quality, models, y)
                for name in ('crop', 'full')}
    report = dict(**paired.SOURCE, participants=len(y), sampled_frames=n_frames,
                  original_frames=original_count, portrait_training_views=refit['views'],
                  lower_outline=check, sessions=repeated, relative_offset=transfer)
    cv = check['supported']
    if (cv['n'] < fusion.MIN_N or min(cv['folds']) == 0
            or cv['paired_change']['lower_mae']['ci95'][1] >= 0):
        raise ValueError('Lower outline lacks evidence against the training mean')
    validation = dict(n=cv['n'], mae_pp=cv['mean']['lower_mae'],
                      training_mean_mae_pp=cv['mean']['mean_mae'], p90_pp=cv['p90_person_mae'])
    fit.update(paired.SOURCE, schema=angles.SCHEMA, fields=list(angles.FIELDS), validation=validation,
               research_only=True, field_validated=False, pose_validated=False)
    return report, fit


def save(out, rows, targets):
    report, weights = evaluate(rows, targets)
    out.mkdir(parents=True, exist_ok=True)
    for filename, data in [('angles_study', report), ('lower_weights', weights)]:
        (out/(filename+'.json')).write_text(json.dumps(data, allow_nan=False, indent=2)+'\n')


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        with TemporaryDirectory() as tmp:
            cache = Path(tmp)
            extract(args.source/'Movement_NoFace.rar', cache/'movies')
            observations = collect(args.source, cache, args.jobs)
        save(args.out, *observations)
    except (OSError, ValueError, subprocess.SubprocessError, cv2.error, RuntimeError):
        parser.exit(2, 'Study failed. Check local inputs, pose detector and output path.\n')
