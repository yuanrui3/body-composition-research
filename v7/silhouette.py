"""Learn four side-outline features from frontal masks without body-fat labels.

Only the BodyM training split's binary masks and supplied grouping map enter the
fit. At application time only the 24 frontal widths are needed. Output values
are a learned representation, not physical measurements or body-fat estimates.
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

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/'samples'/'external'/'bodym'
WEIGHTS = HERE/'results'/'silhouette_weights.json'
SCHEMA = 'bodym-front-to-side-v1'
INPUTS, OUTPUTS = 24, 4
ANCHORS = (.19, .49)
BAND_ENDS = (.15, 1.05)
RIDGE, REPEAT = .03, .5
# Existing local S3 size and ETag listings. Do not access the internet or
# load anthropometric targets or demographic tables alongside the masks.
SPLITS = {
    'train': (6134, 2018, '29c9ebdcf36b359d03afb56b9ca16947114da9fc19f68687da5ab8d3f1f693c8'),
    'testA': (1684, 87, '385caee9d984798b278466c91287d7f41cb2ee8dc109331be8fcca34e3760db7'),
    'testB': (1160, 400, '1d3bc2e54bcda89941a7c19d95ca6390a5dd7b2e973c9b9ee7e8b22ae26243b2'),
}


def profile(mask):
    """Approximate shoulder and hip levels by fractions of standing height.

    Scan only the continuous foreground containing a common torso center.
    A touching limb is part of the measured exterior. Do not fill missing
    rows or use the image boundary as a body edge.
    """
    if mask is None or mask.shape != (960, 720) or mask.dtype != np.uint8:
        raise ValueError('Unexpected mask format')
    if cv2.countNonZero(cv2.inRange(mask, 1, 254)):
        raise ValueError('Expected a binary mask')
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    # A severed mask can make the lower fragment look like a complete
    # standing figure. Reject competing outlines before estimating height.
    largest = max(contours, key=cv2.contourArea)
    threshold = .10*cv2.contourArea(largest)
    if any(c is not largest and cv2.contourArea(c) > threshold for c in contours):
        return None
    left, top, width, height = cv2.boundingRect(largest)
    if top == 0 or top+height == mask.shape[0] or height < 320:
        return None
    length = (ANCHORS[1]-ANCHORS[0])*height
    levels = top + ANCHORS[0]*height + np.linspace(*BAND_ENDS, INPUTS+1)*length
    edges = np.rint(levels).astype(int)
    strip = mask[edges[0]:edges[-1]]
    # Estimate one centerline from the middle half of the torso strip.
    middle = strip[len(strip)//4:3*len(strip)//4, left:left+width]
    counts = np.cumsum(np.count_nonzero(middle, axis=0))
    if not counts[-1]:
        return None
    center = left + int(np.searchsorted(counts, counts[-1]/2))
    a = (strip[:, center::-1] == 0).argmax(axis=1)
    b = (strip[:, center:] == 0).argmax(axis=1)
    spans = (a+b-1)/length
    good = (a > 0) & (b > 0) & (spans >= .15) & (spans <= 1.55)
    if good.mean() < .90:
        return None
    spans[~good] = np.nan
    # The integer bands differ by at most one row.
    bounds = edges-edges[0]
    idx = bounds[:-1, None]+np.arange(np.diff(bounds).max())
    here = idx < bounds[1:, None]
    bands = np.where(here, spans[idx.clip(max=len(spans)-1)], np.nan)
    if (np.isfinite(bands).sum(1) < .5*np.diff(bounds)).any():
        return None
    return np.nanmedian(bands, axis=1)


def read_split(root, split, jobs, train_pixels=frozenset()):
    total, n_people, fingerprint = SPLITS[split]
    raw = (root/(split+'_index.json')).read_bytes()
    if sha256(raw).hexdigest() != fingerprint:
        raise ValueError('Unexpected local BodyM file index')
    index = json.loads(raw)

    def read(name):
        path = root/split/name
        size, tag = index[split+'/'+name]
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError('Unexpected input path')
        buf = path.read_bytes()
        if size != len(buf) or md5(buf).hexdigest() != tag:
            raise ValueError('Unexpected BodyM file contents')
        return buf

    def mask(name):
        data = np.frombuffer(read(name), np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        values = profile(image)
        return sha256(image).digest(), values

    def pair(key):
        return mask('mask/'+key+'.png'), mask('mask_left/'+key+'.png')

    mapping = csv.DictReader(StringIO(read('subject_to_photo_map.csv').decode('utf-8-sig')))
    entries = [(v['photo_id'], v['subject_id']) for v in mapping]
    people = {p for _, p in entries}
    if (len(entries) != total or len({k for k, _ in entries}) != total or len(people) != n_people
            or any(not p or not re.fullmatch(r'[A-Za-z0-9_.-]+', k) for k, p in entries)):
        raise ValueError('Unexpected BodyM pairing')
    with ThreadPoolExecutor(jobs) as pool:
        rows = list(pool.map(pair, [k for k, _ in entries]))

    owners = {}
    for ((_, person), row) in zip(entries, rows):
        for digest, _ in row:
            if owners.setdefault(digest, person) != person:
                owners[digest] = None
    pairs = set()
    counts = Counter()
    grouped = defaultdict(lambda: ({}, {}))
    for (_, person), ((f, front), (s, side)) in zip(entries, rows):
        if (f, s) in pairs:
            counts['duplicate_pair'] += 1
            continue
        pairs.add((f, s))
        if f in train_pixels or s in train_pixels:
            counts['overlap_with_training_pixels'] += 1
        elif owners[f] is None or owners[s] is None:
            counts['ambiguous_pixels'] += 1
        elif front is None or side is None:
            counts['incomplete_outline'] += 1
        else:
            counts['accepted_pairs'] += 1
            front_set, side_set = grouped[person]
            front_set[f] = front
            side_set[s] = side.reshape(OUTPUTS, -1).mean(1)
    # A duplicate front with another side cannot cast two front votes (or vice versa).
    groups = [(np.stack(list(f.values())), np.stack(list(s.values())).mean(0))
              for f, s in grouped.values()]
    summary = dict(source_pairs=total, source_people=n_people, pair_counts=dict(counts),
                   people=len(groups), repeated_front_people=sum(len(f) > 1 for f, _ in groups),
                   front_masks=sum(len(f) for f, _ in groups),
                   side_masks=sum(len(s) for _, s in grouped.values()))
    return groups, summary, people, set(owners)


def fit(groups, repeat_penalty=REPEAT):
    """Weighted cross-view regression plus a within-person variance penalty."""
    if len(groups) < 2 or not np.isfinite(repeat_penalty) or repeat_penalty < 0:
        raise ValueError('Invalid training setup')
    x = np.concatenate([a for a, _ in groups])
    y = np.stack([b for _, b in groups])
    n = np.array([len(a) for a, _ in groups])
    if (x.shape != (n.sum(), INPUTS) or y.shape != (len(groups), OUTPUTS)
            or n.min() < 1 or not np.isfinite(x).all() or not np.isfinite(y).all()
            or x.min() <= 0 or y.min() <= 0):
        raise ValueError('Invalid training silhouettes')
    owner = np.repeat(np.arange(len(n)), n)
    weights = 1/(len(n)*n[owner])
    center = weights @ x
    scale = np.sqrt(weights @ (x-center)**2)
    scale[scale < 1e-8] = 1.
    z = (x-center)/scale
    starts = np.r_[0, np.cumsum(n)[:-1]]
    person_mean = np.add.reduceat(z, starts, axis=0)/n[:, None]
    dev = z-person_mean[owner]
    offset = y.mean(0)
    gram = (z.T*weights) @ z + repeat_penalty*((dev.T*weights) @ dev)
    coef = np.linalg.solve(gram+RIDGE*np.eye(INPUTS), (z.T*weights) @ (y[owner]-offset))
    return dict(schema=SCHEMA, source='BodyM/train', objective='mean_side_outline',
                mask_only=True, anchors=list(ANCHORS), band_ends=list(BAND_ENDS),
                ridge=RIDGE, repeat_penalty=repeat_penalty, people=len(n), front_masks=len(x),
                center=center.tolist(), scale=scale.tolist(), offset=offset.tolist(), coef=coef.tolist())


def load(path=WEIGHTS):
    m = json.loads(Path(path).read_text(encoding='utf-8'))
    if (not isinstance(m, dict) or m.get('schema') != SCHEMA or m.get('source') != 'BodyM/train'
            or m.get('objective') != 'mean_side_outline' or m.get('mask_only') is not True
            or m.get('anchors') != list(ANCHORS) or m.get('band_ends') != list(BAND_ENDS)
            or m.get('ridge') != RIDGE or m.get('repeat_penalty') != REPEAT
            or type(m.get('people')) is not int or type(m.get('front_masks')) is not int
            or not 40 <= m['people'] <= 2018 or not m['people'] <= m['front_masks'] <= 6134):
        raise ValueError('Incompatible silhouette encoder')
    for name, shape in [('center', (INPUTS,)), ('scale', (INPUTS,)),
                        ('offset', (OUTPUTS,)), ('coef', (INPUTS, OUTPUTS))]:
        a = np.asarray(m.get(name))
        if (a.shape != shape or a.dtype.kind not in 'fiu' or not np.isfinite(a).all()
                or (name != 'coef' and np.min(a) <= 0)):
            raise ValueError('Invalid silhouette weights')
        m[name] = a.astype(float)
    return m


def encode(model, widths):
    """Transform (..., 24) visible silhouette widths to (..., 4) learned features."""
    x = np.asarray(widths)
    if (x.shape[-1:] != (INPUTS,) or x.dtype.kind not in 'fiu'
            or not np.isfinite(x).all() or np.any(x <= 0)):
        raise ValueError('Expected positive finite silhouette widths')
    with np.errstate(over='ignore', invalid='ignore'):
        out = (x-model['center'])/model['scale'] @ model['coef'] + model['offset']
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite silhouette features')
    return out


def interval(diff):
    rng = np.random.default_rng(7309)
    boot = rng.choice(diff, (4000, len(diff))).mean(1)
    return dict(mean=float(np.mean(diff)), ci95=np.quantile(boot, [.025, .975]).tolist())


def evaluate(groups, model, plain):
    if len(groups) < 40:
        raise ValueError('Insufficient evaluation coverage')
    losses = []
    repeated = []
    for front, side in groups:
        z, z0 = encode(model, front), encode(plain, front)
        losses.append([abs(model['offset']-side).mean(), abs(z0-side).mean(),
                       abs(z-side).mean(), abs(z.mean(0)-side).mean()])
        if len(front) > 1:
            a, b = np.triu_indices(len(front), 1)
            repeated.append([np.abs(r[a]-r[b]).mean() for r in (z0, z)])
    base, unpenalized, learned, pooled = np.array(losses).T
    result = dict(training_mean_mae=float(base.mean()), ridge_mae=float(unpenalized.mean()),
                  encoder_mae=float(learned.mean()), pooled_encoder_mae=float(pooled.mean()),
                  encoder_minus_training_mean=interval(learned-base),
                  encoder_minus_ridge=interval(learned-unpenalized))
    if len(repeated) >= 40:
        baseline, current = np.array(repeated).T
        result['pair_gap'] = dict(people=len(repeated), ridge=float(baseline.mean()),
                                  encoder=float(current.mean()), encoder_minus_ridge=interval(current-baseline))
    return result


def study(root, jobs):
    train, train_summary, ids, pixels = read_split(root, 'train', jobs)
    model, plain = fit(train), fit(train, 0.)
    report = dict(source='s3://amazon-bodym/', objective='Predict four side-outline widths from 24 front bands.',
                  units='Fraction of approximate torso length. No body fat, metadata or tape labels.',
                  aggregation='Equal weight per supplied subject. Mean over distinct sides is the target.',
                  train=train_summary)
    holdouts = []
    for name in ('testA', 'testB'):
        groups, info, test_ids, _ = read_split(root, name, jobs, pixels)
        if ids & test_ids:
            raise ValueError('Training subjects occur in evaluation')
        holdouts.append(test_ids)
        report[name] = dict(**info, metrics=evaluate(groups, model, plain))
    report['shared_test_subject_keys'] = len(holdouts[0] & holdouts[1])
    return model, report


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--out', type=Path, default=WEIGHTS.parent)
    parser.add_argument('--jobs', type=int, default=4)
    opt = parser.parse_args()
    cv2.setNumThreads(1)
    try:
        weights, results = study(opt.source, opt.jobs)
        opt.out.mkdir(parents=True, exist_ok=True)
        for name, obj in [('weights', weights), ('study', results)]:
            (opt.out/('silhouette_'+name+'.json')).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')
        print('Silhouette study completed')
    except (ValueError, OSError, KeyError, cv2.error, RuntimeError):
        parser.exit(2, 'Check local BodyM masks, split indexes, maps and output folder.\n')
