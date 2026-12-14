"""Separate silhouette experiment on Health&Gait. Outputs are aggregates only."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import file_digest, sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / 'samples/external/health'
TABLE_SHA = '6beffdaafd5531561e95d54e598a4dc4fa025d940e3d18c778155b5918c5e633'
MASK_SHA = '64b99ca2253443f23373e0689169ad3b319914dd7fc0ea491e16cf923a9c3225'
MEMBER = re.compile(r'silhouette/(PA[0-9]{3})/(UGS|FGS)/(WoJ|WJ)_([12])_YOLOV8/([0-9]+)\.jpg')
SPEEDS = ('UGS', 'FGS')
RIDGE = .03
MIN_N = 40
LEVELS = np.linspace(.30, .58, 30)


def checked_digest(path, expected):
    with path.open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != expected:
            raise ValueError('Unexpected Health&Gait input version')


def participants(path):
    labels, groups = {}, {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            key = row['ID'].strip()
            if not re.fullmatch(r'PA[0-9]{3}', key) or key in labels:
                raise ValueError('Unexpected measurement grouping')
            def value(k):
                try:
                    return float(row[k].strip().replace(',', '.'))
                except ValueError:
                    return np.nan
            complete = (18 <= value('Age') <= 120 and value('Sex') in (0, 1)
                        and 50 < value('Height') < 280 and 10 < value('Weight') < 600)
            labels[key] = value('Percentage_fat_mass') if complete else None
            if complete:
                groups[key] = int(value('Sex'))
    return labels, groups


def describe(mask):
    """Replicate the frozen v4 profile. Each band pools five horizontal runs."""
    if mask[[0, -1]].any() or mask[:, [0, -1]].any():
        return None
    ys = np.flatnonzero(mask.any(1))
    if len(ys) < 96 or np.diff(ys).max() > 1:
        return None
    rows = mask[ys[np.rint((len(ys)-1)*LEVELS).astype(int)]]
    # Boundaries are paired within each row since the border is empty.
    row, edge = np.nonzero(np.diff(rows, axis=1))
    longest = np.zeros(30, dtype=int)
    np.maximum.at(longest, row[::2], edge[1::2]-edge[::2])
    profile = np.median(longest.reshape(6, 5), axis=1)/len(ys)
    return profile if .04 < np.median(profile) < .42 else None


def measure(payload):
    vectors = []
    for buf in payload:
        with Image.open(BytesIO(buf)) as im:
            if im.format != 'JPEG':
                raise ValueError('Unexpected mask format')
            profile = describe(np.asarray(im.convert('L')) > 127)
        if profile is not None:
            vectors.append(profile)
    return (np.median(vectors, axis=0) if len(vectors) >= 3 else None), len(vectors)


def selection(archive, labels):
    slots = defaultdict(list)
    for f in archive.infolist():
        m = MEMBER.fullmatch(f.filename)
        if not m or not 0 < f.file_size <= 2_000_000:
            raise ValueError('Unexpected archive member')
        slots[m.group(1, 2, 3, 4)].append((int(m[5]), f.filename))
    if {key[0] for key in slots} != set(labels):
        raise ValueError('Unmatched image and measurement groups')
    for key, files in slots.items():
        if len(files) < 24 or len({f[0] for f in files}) != len(files):
            raise ValueError('Incomplete or repeated numbering')
        files.sort()
        if labels[key[0]] is not None:
            yield key, [files[j][1] for j in np.linspace(0, len(files)-1, 24).round().astype(int)]


def read(source, jobs):
    table, masks = source/'patients_measures.csv', source/'silhouettes.zip'
    checked_digest(table, TABLE_SHA)
    checked_digest(masks, MASK_SHA)
    labels, groups = participants(table)
    clips = defaultdict(dict)
    qc = Counter()
    with ZipFile(masks) as z, ProcessPoolExecutor(max_workers=jobs) as pool:
        slots = list(selection(z, labels))
        for start in range(0, len(slots), 48):
            block = slots[start:start+48]
            batches = ([z.read(name) for name in names] for _, names in block)
            for ((key, *slot), _), (profile, n) in zip(block, pool.map(measure, batches), strict=True):
                qc['sampled_frames'] += 24
                qc['accepted_frames'] += n
                if profile is not None:
                    clips[key][tuple(slot)] = profile
                    qc['usable_clips'] += 1
            if (start+48) % 480 == 0:
                print('Silhouette clips checked', start+48, flush=True)
    if (len(labels), len(slots), qc['accepted_frames'], qc['usable_clips']) != (398, 3122, 60926, 3122):
        raise ValueError('Did not reproduce the archived mask checks')
    return labels, clips, dict(qc), groups


def folds(keys):
    if len(set(keys)) != len(keys) or len(keys) < 5:
        raise ValueError('Require distinct participants')
    ranks = np.argsort(np.argsort([sha256(('gait1/'+k).encode()).digest() for k in keys]))
    return ranks % 5


def predict(train_x, eval_x, target, fold):
    """One or two orientations per person, always keeping the person together."""
    if (train_x.ndim != 3 or train_x.shape != eval_x.shape or
            target.shape != fold.shape or target.shape != (len(train_x),) or
            set(fold) != set(range(5)) or not np.isfinite(train_x).all()
            or not np.isfinite(eval_x).all() or not np.isfinite(target).all()):
        raise ValueError('Invalid paired regression inputs')
    out = np.empty(train_x.shape[:2])
    for j in range(5):
        hold = fold == j
        x = train_x[~hold].reshape(-1, train_x.shape[-1])
        y = np.repeat(target[~hold], train_x.shape[1])
        center, sd = x.mean(0), x.std(0)
        sd[sd < 1e-9] = 1.
        z = (x-center)/sd
        penalty = RIDGE * len(x) * np.eye(x.shape[1])
        coef = np.linalg.solve(z.T@z+penalty, z.T@(y-y.mean()))
        out[hold] = y.mean() + ((eval_x[hold]-center)/sd)@coef
    return out


def difference(a, b):
    """Mean paired change in absolute error, one row per adult."""
    diff = a-b
    rng = np.random.default_rng(9210)
    sample = np.concatenate([rng.choice(diff, (100, len(diff))).mean(1) for _ in range(40)])
    return dict(mean=float(diff.mean()), ci95=np.quantile(sample, [.025, .975]).tolist(),
                helped=int((diff < -1e-9).sum()), hurt=int((diff > 1e-9).sum()))


def profiles(anchor, auxiliary):
    """Synthetic masking occurs AFTER the complete frame and clip quality checks."""
    if anchor.shape != auxiliary.shape or anchor.ndim != 3 or anchor.shape[1:] != (2,6):
        raise ValueError('Expected two directions and six widths')
    upper = anchor[:, :, :3]
    lower = auxiliary[:, ::-1, 3:]
    return dict(upper_only=upper,
                upper_plus_opposite_lower=np.concatenate([upper, lower], axis=-1),
                complete=anchor,
                complete_plus_opposite_lower=np.concatenate([upper, .5*(anchor[:, :, 3:]+lower)], axis=-1),
                both_complete=.5*(anchor + auxiliary[:, ::-1]))


def paired(plain, jacket, target, fold, groups=None):
    if len(target) < MIN_N:
        return dict(n=len(target))
    main, stress = profiles(plain, plain), profiles(plain, jacket)
    predictions = {k: predict(x, x, target, fold) for k,x in main.items()}
    for k in ('upper_plus_opposite_lower', 'complete_plus_opposite_lower'):
        predictions[k+'_jacket'] = predict(main[k], stress[k], target, fold)
    predictions['training_mean'] = predict(np.ones_like(plain), np.ones_like(plain), target, fold)
    errors = {k: p-target[:, None] for k,p in predictions.items()}
    loss = {k: np.abs(e).mean(1) for k,e in errors.items()}
    scores = {k: dict(mae=float(loss[k].mean()), bias=float(e.mean()),
                      rmse=float(np.sqrt((e**2).mean()))) for k,e in errors.items()}
    pairs = [('upper_plus_opposite_lower','upper_only'),
             ('upper_plus_opposite_lower','complete'),
             ('complete_plus_opposite_lower','complete'), ('both_complete','complete'),
             ('upper_plus_opposite_lower_jacket','upper_only'),
             ('complete_plus_opposite_lower_jacket','complete'),
             ('upper_plus_opposite_lower_jacket','upper_plus_opposite_lower'),
             ('complete_plus_opposite_lower_jacket','complete_plus_opposite_lower')]
    out = dict(n=len(target), fold_sizes=np.bincount(fold).tolist(), scores=scores,
               change={a+' minus '+b: difference(loss[a],loss[b]) for a,b in pairs})
    if groups is not None:
        # Post-hoc inspection of the same held-out errors. No group-specific fitting.
        if groups.shape != target.shape or not np.isin(groups, (0,1)).all():
            raise ValueError('Unexpected group codes')
        by_group = {}
        for code in (0,1):
            mask = groups == code
            group = dict(n=int(mask.sum()))
            by_group[str(code)] = group
            if group['n'] >= MIN_N:
                group['scores'] = {k:dict(mae=float(loss[k][mask].mean()),
                                          bias=float(e[mask].mean())) for k,e in errors.items()}
                group['change'] = {a+' minus '+b: difference(loss[a][mask],loss[b][mask])
                                   for a,b in pairs}
        out['posthoc_by_reported_sex_code'] = by_group
    return out


def evaluate(labels, clips, speed, groups):
    keys, all_keys, historical, plain, jacket = [], [], [], [], []
    for key, sample in clips.items():
        if labels[key] is None or not 0 < labels[key] < 100:
            continue
        dirs = [d for d in ('1','2') if all((speed,c,d) in sample for c in ('WoJ','WJ'))]
        if not dirs:
            continue
        a, b = [np.stack([sample[speed,c,d] for d in dirs]) for c in ('WoJ','WJ')]
        historical.append(a.mean(0))
        all_keys.append(key)
        if len(dirs) == 2:
            plain.append(a)
            jacket.append(b)
            keys.append(key)
    # The older comparator required just one direction with both clothing conditions.
    x = np.stack(historical)[:,None,:]
    y = np.array([labels[k] for k in all_keys])
    old = predict(x,x,y,folds(all_keys))[:,0]
    mae = float(np.abs(old-y).mean())
    expected = {'UGS': (382, 4.742451733157703), 'FGS': (383, 4.836072095464447)}
    if len(y) != expected[speed][0] or abs(mae-expected[speed][1]) > 1e-9:
        raise ValueError('Historical baseline did not reproduce')
    report = paired(np.stack(plain), np.stack(jacket), np.array([labels[k] for k in keys]),
                    folds(keys), np.array([groups[k] for k in keys]))
    report['historical'] = dict(n=len(y), no_jacket_mae=mae)
    return report


def report(labels, clips, qc, groups):
    return dict(study='v9-gait-control-1', reference='Health&Gait Tanita BIA', units='percentage points',
                modality='walking silhouettes', simulated_missing_bands=True,
                frozen_photo_model=dict(applicable=False, matched_rgb_sessions=0,
                                        predictions=0, reason='No RGB camera views in the retained archive'),
                records=len(labels), adult_complete_metadata=sum(v is not None for v in labels.values()),
                adult_valid_bia=sum(v is not None and 0 < v < 100 for v in labels.values()),
                qc=qc, ridge=RIDGE, bootstrap_resamples=4000,
                by_speed={s:evaluate(labels, clips, s, groups) for s in SPEEDS})


def save(data, path):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path, default=HERE/'results/gait_control.json')
    parser.add_argument('--jobs', type=int, default=2, choices=(1,2))
    args = parser.parse_args()
    save(report(*read(args.source, args.jobs)), args.out)
