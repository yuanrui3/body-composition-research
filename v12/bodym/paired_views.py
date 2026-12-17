"""One frontal BodyM mask versus the same mask and its supplied left-side partner.

Outcomes are waist, hip and chest circumferences relative to height. All joins,
raw profiles and predictions live only in memory. No body-fat target is present.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import md5, sha256
from io import StringIO
import json
import os
from pathlib import Path
import re
import sys

import cv2
import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from v8 import bodym as v8

silhouette = v8.silhouette
WIDTH = silhouette.INPUTS
TASKS = (*v8.FIELDS, 'average')


def anchors(entries, rows, blocked_ids, blocked_pixels):
    """Retain one valid supplied pair for each distinct front within a person."""
    owner = {}
    for (_, subject), pair in zip(entries, rows, strict=True):
        for digest, _ in pair:
            if owner.setdefault(digest, subject) != subject:
                owner[digest] = None
    kept = defaultdict(dict)
    counts = Counter()
    seen = set()
    for (_, subject), ((f, front), (s, side)) in zip(entries, rows, strict=True):
        if subject in blocked_ids:
            counts['earlier_subject'] += 1
        elif f in blocked_pixels or s in blocked_pixels:
            counts['earlier_pixels'] += 1
        elif owner[f] is None or owner[s] is None:
            counts['ambiguous_owner'] += 1
        elif (f, s) in seen:
            counts['duplicate_pair'] += 1
        elif front is None or side is None:
            counts['incomplete_outline'] += 1
        else:
            # A repeated front can occur with different valid sides. Choose by
            # side pixel digest, independent of labels and input file order.
            if f in kept[subject]:
                counts['repeated_front'] += 1
            else:
                counts['used'] += 1
            if f not in kept[subject] or s < kept[subject][f][0]:
                kept[subject][f] = s, np.concatenate((front, side))
        seen.add((f, s))
    return kept, dict(counts), set(owner)


def read_split(root, name, jobs, earlier):
    count, people, digest = silhouette.SPLITS[name]
    raw = (root / (name + '_index.json')).read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError('Unexpected BodyM index')
    index = json.loads(raw)
    base = root.resolve()

    def read(file):
        path = root / name / file
        if path.is_symlink() or not path.resolve().is_relative_to(base):
            raise ValueError('Unexpected input path')
        size, etag = index[name + '/' + file]
        data = path.read_bytes()
        if len(data) != size or md5(data).hexdigest() != etag:
            raise ValueError('Unexpected BodyM contents')
        return data

    def table(file):
        return csv.DictReader(StringIO(read(file).decode('utf-8-sig')))

    def mask(file):
        buf = np.frombuffer(read(file), np.uint8)
        image = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        profile = silhouette.profile(image)
        return sha256(image).digest(), profile

    def pair(photo):
        return mask('mask/' + photo + '.png'), mask('mask_left/' + photo + '.png')

    entries = [(r['photo_id'], r['subject_id']) for r in table('subject_to_photo_map.csv')]
    subjects = {p for _, p in entries}
    photos = {k for k, _ in entries}
    ids, keys, pixels = earlier
    if (len(entries) != count or len(photos) != count or len(subjects) != people or photos & keys
            or any(not p or not re.fullmatch('[A-Za-z0-9_.-]+', k) for k, p in entries)):
        raise ValueError('Invalid split or repeated photo keys')
    targets = v8._labels(table('measurements.csv'), subjects)
    with ThreadPoolExecutor(jobs) as pool:
        rows = list(pool.map(pair, [k for k, _ in entries]))
    kept, counts, all_pixels = anchors(entries, rows, ids, pixels)
    order = sorted(kept, key=lambda p: sha256(('bodym-v8/' + p).encode()).digest())
    groups = [(np.stack([x for _, x in kept[p].values()]), targets[p]) for p in order]
    summary = dict(source_people=people, source_pairs=count, people=len(groups), pair_counts=counts,
                   distinct_sides=len({s for p in kept for s, _ in kept[p].values()}),
                   shared_keys_with_earlier=len(subjects & ids),
                   shared_pixel_hashes_with_earlier=len(all_pixels & pixels))
    return groups, summary, (ids | subjects, keys | photos, pixels | all_pixels)


def split_params(params, width):
    a = width*v8.HIDDEN
    b = a + v8.HIDDEN
    c = b + v8.HIDDEN*v8.OUTPUTS
    return (params[:a].reshape(width, v8.HIDDEN), params[a:b],
            params[b:c].reshape(v8.HIDDEN, v8.OUTPUTS), params[c:])


def objective(params, z, y, w, penalty):
    """v8 shared tanh objective with variable-width input."""
    encoder, bias, heads, base = split_params(params, z.shape[1])
    hidden = np.tanh(z @ encoder + bias)
    residual = hidden @ heads + base - y
    grad = residual * w[:, None]
    delta = (grad @ heads.T) * (1-hidden**2)
    error = (grad*residual).sum() + penalty*params.dot(params)
    gradient = np.concatenate([(z.T @ delta).ravel(), delta.sum(0),
                               (hidden.T @ grad).ravel(), grad.sum(0)])
    return float(error)/2, gradient + penalty*params


def fit(groups, paired, family, penalty):
    """Each subject votes once across all anchors in both input conditions."""
    m, front, y, w = v8._prepare([(x[:, :WIDTH], t) for x, t in groups])
    model = dict(penalty=penalty, offset=m['offset'], sd=m['sd'], family=family)
    z = front
    model.update(center=m['center'], scale=m['scale'])
    if paired:
        other, side, _, _ = v8._prepare([(x[:, WIDTH:], t) for x, t in groups])
        for key in ('center', 'scale'):
            model[key] = np.concatenate([m[key], other[key]])
        z = np.hstack([front, side])
    width = z.shape[1]
    if family == 'ridge':
        model['coef'] = np.linalg.solve((z.T*w) @ z + penalty*np.eye(width), (z.T*w) @ y)
    elif family == 'shared':
        rng = np.random.default_rng(v8.SEED)
        init = np.concatenate([rng.normal(0, width**-.5, width*v8.HIDDEN), np.zeros(v8.HIDDEN),
                               rng.normal(0, v8.HIDDEN**-.5, v8.HIDDEN*v8.OUTPUTS), np.zeros(v8.OUTPUTS)])
        res = minimize(objective, init, args=(z, y, w, penalty), jac=True, method='L-BFGS-B',
                       options=dict(maxiter=5000, ftol=1e-8, gtol=1e-5, maxcor=20))
        if not res.success or not np.isfinite(res.fun) or not np.isfinite(res.x).all():
            raise ValueError('Shared network fit failed')
        model.update(params=res.x, iterations=int(res.nit))
    else:
        raise ValueError('Unknown model family')
    return model


def predict(model, x):
    width = len(model['center'])
    if width not in (WIDTH, 2*WIDTH) or x.ndim != 2 or x.shape[1] < width:
        raise ValueError('Missing input bands')
    z = (x[:, :width]-model['center'])/model['scale']
    if model['family'] == 'ridge':
        log_pred = z @ model['coef']
    else:
        encoder, bias, heads, base = split_params(model['params'], width)
        log_pred = np.tanh(z @ encoder + bias) @ heads + base
    out = np.exp(log_pred * model['sd'] + model['offset'])
    if not np.isfinite(out).all() or np.any(out <= 0):
        raise ValueError('Invalid predicted ratio')
    return out


def errors(model, groups):
    sizes = np.array([len(x) for x, _ in groups])
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    y = np.stack([target for _, target in groups])
    pred = predict(model, np.concatenate([x for x, _ in groups]))
    e = abs(pred - np.repeat(y, sizes, axis=0))
    return np.add.reduceat(e, starts, axis=0)/sizes[:, None]


def select(groups, paired, family):
    grid = v8.RIDGE if family == 'ridge' else v8.PENALTIES
    scores = np.zeros(len(grid))
    for fold in range(v8.FOLDS):
        train = [g for i, g in enumerate(groups) if i % v8.FOLDS != fold]
        valid = [g for i, g in enumerate(groups) if i % v8.FOLDS == fold]
        for j, penalty in enumerate(grid):
            model = fit(train, paired, family, penalty)
            scores[j] += errors(model, valid).mean(1).sum()
    scores /= len(groups)
    best = grid[int(scores.argmin())]
    model = fit(groups, paired, family, best)
    return model, dict(penalties=list(grid), folds=v8.FOLDS, validation_mae=scores.tolist(),
                       penalty=best, iterations=model.get('iterations'))


def two_front_error(model, group):
    """Expected absolute error for averaging any two distinct front predictions."""
    x, y = group
    if len(x) < 2:
        raise ValueError('Two distinct front masks are required')
    pred = predict(model, x)
    a, b = np.triu_indices(len(x), 1)
    return abs((pred[a]+pred[b])/2-y).mean(axis=0)


def compare(left, paired, label):
    if paired.shape != left.shape or len(left) < 40:
        raise ValueError('Insufficient paired coverage')

    def summarize(a):
        return dict(zip(TASKS, [*a.mean(0).tolist(), float(a.mean())], strict=True))

    change = paired - left
    intervals = [silhouette.interval(v) for v in (*change.T, change.mean(1))]
    return dict(people=len(left), **{label: summarize(left)}, front_side=summarize(paired),
                paired_minus_baseline=dict(zip(TASKS, intervals, strict=True)))


def evaluate(groups, models):
    paired = errors(models['front_side'], groups)
    primary = compare(errors(models['front'], groups), paired, 'front')
    repeat = [i for i, (x, _) in enumerate(groups) if len(x) >= 2]
    control = dict(people=len(repeat))
    if len(repeat) >= 40:
        two = np.stack([two_front_error(models['front'], groups[i]) for i in repeat])
        control = compare(two, paired[repeat], 'two_front')
    return dict(one_front=primary, two_front_control=control)


def study(root, jobs):
    train, summary, earlier = read_split(root, 'train', jobs, (set(), set(), set()))
    result = dict(source='BodyM', units='absolute error in circumference divided by height',
                  scope='Measured geometry only. BodyM has no body-fat target.',
                  train=summary, selection={})
    models = {}
    for family in ('shared', 'ridge'):
        models[family], result['selection'][family] = {}, {}
        for paired, label in enumerate(('front', 'front_side')):
            model, info = select(train, bool(paired), family)
            models[family][label] = model
            result['selection'][family][label] = info
            print('Fitted', family, label, info['penalty'], flush=True)
    for name in ('testA', 'testB'):
        groups, summary, earlier = read_split(root, name, jobs, earlier)
        result[name] = dict(**summary, **{key: evaluate(groups, m) for key, m in models.items()})
        print('Scored', name, len(groups), flush=True)
    return result


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=silhouette.SOURCE)
    parser.add_argument('--out', type=Path, default=HERE/'results.json')
    parser.add_argument('--jobs', type=int, default=1)
    options = parser.parse_args()
    cv2.setNumThreads(1)
    results = study(options.source, options.jobs)
    options.out.write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')
