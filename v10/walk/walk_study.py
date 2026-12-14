"""Paired, participant-disjoint tests of extra silhouette regions on Health&Gait."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'v9'))
import gait_control as gait

THIGH = np.linspace(.60, .71, 15)
TIMES = (np.arange(8)+.5)/8
SLOTS = tuple((c, d) for c in ('WoJ', 'WJ') for d in ('1', '2'))


@dataclass
class Clip:
    old: np.ndarray
    still: np.ndarray | None
    median: np.ndarray | None
    still_digest: bytes | None
    legacy_n: int
    good_n: int
    timed: np.ndarray | None = None
    hashes: tuple = ()


def lower(mask):
    """Sum the two largest runs per row, ignoring the stride gap. Mask passed v9 QC."""
    ys = np.flatnonzero(mask.any(1))
    rows = mask[ys[np.rint((len(ys)-1)*THIGH).astype(int)]]
    rid, edge = np.nonzero(np.diff(rows, axis=1))
    lengths = edge[1::2]-edge[::2]
    # At least one foreground run per selected row and empty borders from v9.
    split = np.flatnonzero(np.diff(rid[::2]))+1
    if len(split) != len(THIGH)-1:
        raise ValueError('Thigh sampling needs foreground on every row')
    widths = [np.sort(chunk)[-2:].sum() for chunk in np.split(lengths, split)]
    return np.median(np.array(widths).reshape(3, 5), axis=1)/len(ys)


def measure(payload):
    old, vectors, times, hashes = [], [], [], []
    for i, buf in enumerate(payload):
        with Image.open(BytesIO(buf)) as im:
            if im.format != 'JPEG':
                raise ValueError('Unexpected silhouette format')
            mask = np.asarray(im.convert('L')) > 127
        profile = gait.describe(mask)
        if profile is None:
            continue
        old.append(profile)
        x = np.concatenate((profile, lower(mask)))
        if not np.all((.02 < x) & (x < .42)):
            continue
        vectors.append(x)
        times.append(i)
        hashes.append(sha256(mask.tobytes()).digest())
    if len(old) < 3:
        raise ValueError('Unexpected loss of historical clip')
    if len(vectors) < 3:
        return Clip(np.median(old, axis=0), None, None, None, len(old), len(vectors))
    targets = np.r_[.5, TIMES]*(len(payload)-1)
    mid, *ranks = np.argmin(abs(np.array(times)-targets[:, None]), axis=1)
    return Clip(np.median(old, axis=0), vectors[mid], np.median(vectors, axis=0),
                hashes[mid], len(old), len(vectors), np.asarray(vectors)[ranks],
                tuple(hashes[r] for r in ranks))


def read(source, jobs):
    table, masks = source/'patients_measures.csv', source/'silhouettes.zip'
    gait.checked_digest(table, gait.TABLE_SHA)
    gait.checked_digest(masks, gait.MASK_SHA)
    labels, groups = gait.participants(table)
    clips = defaultdict(dict)
    qc = Counter()
    with ZipFile(masks) as z, ProcessPoolExecutor(max_workers=jobs) as pool:
        slots = list(gait.selection(z, labels))
        for start in range(0, len(slots), 48):
            block = slots[start:start+48]
            batches = ([z.read(name) for name in names] for _, names in block)
            for ((key, *slot), _), clip in zip(block, pool.map(measure, batches), strict=True):
                clips[key][tuple(slot)] = clip
                qc['sampled_frames'] += 24
                qc['v9_frames'] += clip.legacy_n
                qc['v10_frames'] += clip.good_n
                qc['v9_clips'] += 1
                qc['v10_clips'] += int(clip.still is not None)
            if (start+48) % 480 == 0:
                print('Silhouette clips checked', start+48, flush=True)
    if (len(labels), qc['sampled_frames'], qc['v9_frames'], qc['v9_clips']) != (398, 74928, 60926, 3122):
        raise ValueError('Failed to reproduce v9 archive checks')
    return labels, clips, groups, dict(qc)


def verify_legacy(labels, clips, groups, previous):
    values = {k: {slot: clip.old for slot, clip in c.items()} for k, c in clips.items()}
    for speed in gait.SPEEDS:
        actual = gait.evaluate(labels, values, speed, groups)
        expected = previous['by_speed'][speed]
        for panel, ref in [(actual, expected)] + [
                (actual['posthoc_by_reported_sex_code'][key], expected['posthoc_by_reported_sex_code'][key])
                for key in ('0', '1')]:
            if panel['n'] != ref['n']:
                raise ValueError('v9 sample size mismatch')
            for arm, score in ref['scores'].items():
                for metric, value in score.items():
                    if not np.isclose(panel['scores'][arm][metric], value, rtol=0, atol=1e-9):
                        raise ValueError('v9 score mismatch')
        if actual['fold_sizes'] != expected['fold_sizes']:
            raise ValueError('v9 fold size mismatch')


def designs(plain, jacket):
    """Both directions appear as anchors for one-view and donor comparisons."""
    if plain.shape != jacket.shape or plain.ndim != 3 or plain.shape[1:] != (2, 9):
        raise ValueError('Expected two directions of nine widths per person')
    mean = plain.mean(1, keepdims=True)
    swapped = plain[:, ::-1]
    return dict(torso=mean[:, :, :3],
                torso_hip=mean[:, :, :6],
                torso_thigh=mean[:, :, [0, 1, 2, 6, 7, 8]],
                both=mean,
                one_torso=plain[:, :, :3],
                one_both=plain,
                one_lower=np.concatenate([np.repeat(mean[:, :, :3], 2, axis=1), plain[:, :, 3:]], axis=2),
                split=np.concatenate([plain[:, :, :3], swapped[:, :, 3:]], axis=2),
                jacket=(plain+jacket[:, ::-1])/2)


PAIRS = (
    ('both', 'torso'), ('torso_hip', 'torso'), ('torso_thigh', 'torso'),
    ('both', 'torso_hip'), ('both', 'torso_thigh'), ('both', 'one_both'),
    ('torso', 'one_torso'), ('one_both', 'one_torso'),
    ('split', 'one_torso'), ('split', 'one_both'), ('jacket', 'both'),
    ('one_lower', 'torso'), ('both', 'one_lower')
)


def predict(plain, jacket, y, fold):
    arms = designs(plain, jacket)
    out = {}
    for arm, x in arms.items():
        # Duplicating the two-direction training mean preserves the same ridge fit.
        train = np.repeat(arms['both'], 2, axis=1) if arm == 'jacket' else x
        out[arm] = gait.predict(train, x, y, fold)
    return out


def interaction(change, women):
    """Difference in paired improvement, with independent within-group draws."""
    rng = np.random.default_rng(10117)
    a, b = change[women], change[~women]
    sample = rng.choice(a, (4000, len(a))).mean(1)-rng.choice(b, (4000, len(b))).mean(1)
    return dict(mean=float(a.mean()-b.mean()), ci95=np.quantile(sample, [.025, .975]).tolist())


def report(predictions, y, groups):
    if y.ndim != 1 or groups.shape != y.shape or not np.isin(groups, [0, 1]).all():
        raise ValueError('Expected reported sex code 0 or 1 per person')
    if not np.isfinite(y).all() or not np.all((0 < y) & (y < 100)):
        raise ValueError('Invalid reference')
    if any(p.ndim != 2 or len(p) != len(y) or p.shape[1] not in (1, 2)
           or not np.isfinite(p).all() for p in predictions.values()):
        raise ValueError('Invalid prediction panel')
    err = {k: p-y[:, None] for k, p in predictions.items()}
    loss = {k: abs(e).mean(1) for k, e in err.items()}
    result = {}
    for name, keep in [('all', np.ones(len(y), bool)), ('women', groups == 0), ('men', groups == 1)]:
        panel = result[name] = {'n': int(keep.sum())}
        if keep.sum() < gait.MIN_N:
            continue
        panel['scores'] = {k: dict(mae=float(loss[k][keep].mean()), bias=float(e[keep].mean()))
                           for k, e in err.items()}
        panel['change'] = {a+' minus '+b: gait.difference(loss[a][keep], loss[b][keep]) for a, b in PAIRS}
    if min(result['women']['n'], result['men']['n']) >= gait.MIN_N:
        result['women_minus_men_change'] = {
            a+' minus '+b: interaction(loss[a]-loss[b], groups == 0) for a, b in PAIRS}
    return result


def usable(slots, speed):
    selected = [slots.get((speed, c, d)) for c, d in SLOTS]
    return all(v is not None and v.still is not None for v in selected) and len(
        {v.still_digest for v in selected}) == len(selected)


def counts(keys, groups):
    return dict(all=len(keys), women=sum(groups[k] == 0 for k in keys), men=sum(groups[k] == 1 for k in keys))


def timing(plain, y, fold, sex):
    """Sensitivity to time sampled. Use one fitted comparison per target time."""
    if plain.shape != (len(y), 2, len(TIMES), 9):
        raise ValueError('Unexpected time series shape')
    mean = plain.mean(axis=1)
    def losses(ncols):
        out = []
        for j in range(len(TIMES)):
            x = mean[:, j:j+1, :ncols]
            out.append(abs(gait.predict(x, x, y, fold)[:, 0]-y))
        return np.stack(out, axis=1)
    upper, both = losses(3), losses(9)
    out = {'fraction': TIMES.tolist()}
    for label, use in [('all', np.ones(len(sex), bool)), ('women', sex == 0), ('men', sex == 1)]:
        if use.sum() < gait.MIN_N:
            continue
        a, b = upper[use], both[use]
        out[label] = dict(torso_mae=float(a.mean()), both_mae=float(b.mean()),
                          change_by_time=(b-a).mean(0).tolist(),
                          change=gait.difference(b.mean(1), a.mean(1)))
    if 'women' in out and 'men' in out:
        out['women_minus_men_change'] = interaction((both-upper).mean(1), sex == 0)
    return out


def hip_target(path):
    """Separate size-regression target, used only after body-fat prediction."""
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return {r['ID'].strip(): 100*float(r['HipC'].replace(',', '.'))/float(r['Height'].replace(',', '.'))
                for r in csv.DictReader(stream) if r['HipC'].strip() and r['Height'].strip()}


def hip_check(plain, h, fold, sex):
    if not np.isfinite(h).all() or (h <= 0).any():
        raise ValueError('Missing hip ratio')
    x = plain.mean(axis=1, keepdims=True)
    out, loss = {}, {}
    for k, n in [('torso', 3), ('torso_hip', 6), ('both', 9)]:
        z = x[:, :, :n]
        loss[k] = abs(gait.predict(z, z, h, fold)[:, 0]-h)
    for k, use in [('all', np.ones(len(sex), bool)), ('women', sex == 0), ('men', sex == 1)]:
        if use.sum() < gait.MIN_N:
            continue
        out[k] = dict(mae={arm:float(v[use].mean()) for arm, v in loss.items()},
                      change={arm+' minus torso':gait.difference(loss[arm][use], loss['torso'][use])
                              for arm in ('torso_hip', 'both')})
    return out


def evaluate(labels, clips, groups, speed, hip):
    eligible = [k for k, v in labels.items() if v is not None and 0 < v < 100]
    legacy = [k for k in eligible if all((speed, c, d) in clips[k] for c, d in SLOTS)]
    keys = [k for k in legacy if usable(clips[k], speed)]
    # Preserve the original participant split even if an extra quality check removes a person.
    old_fold = dict(zip(legacy, gait.folds(legacy), strict=True))
    fold = np.array([old_fold[k] for k in keys])
    y, sex = np.array([labels[k] for k in keys]), np.array([groups[k] for k in keys])
    out = dict(eligible=counts(eligible, groups), historical=counts(legacy, groups),
               paired=counts(keys, groups), fold_sizes=np.bincount(fold).tolist(),
               hip_check={'units': '100 times hip circumference divided by height'})
    for kind in ('still', 'median'):
        plain, jacket = [np.stack([[getattr(clips[k][speed, c, d], kind) for d in ('1', '2')] for k in keys])
                         for c in ('WoJ', 'WJ')]
        out[kind] = report(predict(plain, jacket, y, fold), y, sex)
        out['hip_check'][kind] = hip_check(plain, np.array([hip[k] for k in keys]), fold, sex)
    paired = [[clips[k][speed, 'WoJ', d] for d in ('1', '2')] for k in keys]
    if any(x == y_ for a, b in paired for x, y_ in zip(a.hashes, b.hashes, strict=True)):
        raise ValueError('Duplicate masks across directions')
    timed = np.stack([[clip.timed for clip in pair] for pair in paired])
    out['timing_sensitivity'] = timing(timed, y, fold, sex)
    return out


def study(source, jobs):
    labels, clips, groups, qc = read(source, jobs)
    previous = json.loads((gait.HERE/'results/gait_control.json').read_text())
    verify_legacy(labels, clips, groups, previous)
    hip = hip_target(source/'patients_measures.csv')
    return dict(study='v10-walking-region-1', reference='Health&Gait Tanita BIA',
                units='percentage points', bias='estimate minus reference', modality='silhouette masks',
                frozen_photo_model_evaluated=False, historical_scores_reproduced=True,
                records=len(labels), qc=qc, ridge=gait.RIDGE, bootstrap_resamples=4000,
                by_speed={s: evaluate(labels, clips, groups, s, hip) for s in gait.SPEEDS})


if __name__ == '__main__':
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source', type=Path, default=gait.ROOT)
    cli.add_argument('--out', type=Path, default=HERE/'results.json')
    cli.add_argument('--jobs', type=int, choices=(1, 2, 3, 4), default=2)
    args = cli.parse_args()
    gait.save(study(args.source, args.jobs), args.out)
