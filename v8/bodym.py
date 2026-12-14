"""Train three height-normalized BodyM geometry tasks on frontal silhouette bands.

Input is always the 24 widths shared with the v7 mask projection. The regression
targets are computed from the scan measurement table. A subject's distinct
frontal masks share one vote. No body-fat labels are used in this module.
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

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / 'v7'))
import silhouette

WEIGHTS = HERE / 'results' / 'bodym_weights.json'
SCHEMA = 'bodym-girth-1'
TARGETS = ('waist', 'hip', 'chest')
FIELDS = tuple(name + '_per_height' for name in TARGETS)
INPUTS = silhouette.INPUTS
OUTPUTS = len(TARGETS)
HIDDEN = 12
RIDGE = (.01, .1, 1.)
PENALTIES = (.0003, .003, .03)
FOLDS = 3
SEED = 7301


def _labels(records, people):
    result = {}
    for row in records:
        person = row['subject_id']
        values = np.asarray([row[k] for k in (*TARGETS, 'height')], float)
        if person in result or not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError('Invalid BodyM measurement table')
        result[person] = values[:OUTPUTS] / values[-1]
    if result.keys() != people:
        raise ValueError('Measurement and image keys disagree')
    return result


def _group(entries, rows, train_pixels):
    # Match v7 mask eligibility. A valid side is required to keep the comparison
    # on the same population. Its width is never passed to the model.
    owners = {}
    for (_, person), pair in zip(entries, rows, strict=True):
        for key, _ in pair:
            if owners.setdefault(key, person) != person:
                owners[key] = None
    counts = Counter()
    seen = set()
    fronts = defaultdict(dict)
    for (_, person), ((f, front), (s, side)) in zip(entries, rows, strict=True):
        if (f, s) in seen:
            counts['duplicate_pair'] += 1
            continue
        seen.add((f, s))
        if f in train_pixels or s in train_pixels:
            counts['overlap_with_training_pixels'] += 1
        elif owners[f] is None or owners[s] is None:
            counts['ambiguous_pixels'] += 1
        elif front is None or side is None:
            counts['incomplete_outline'] += 1
        else:
            counts['accepted_pairs'] += 1
            fronts[person][f] = front
    return fronts, dict(counts), set(owners)


def read_split(root, split, jobs=2, train_ids=frozenset(), train_pixels=frozenset()):
    count, persons, digest = silhouette.SPLITS[split]
    raw = (root / (split + '_index.json')).read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError('Unexpected BodyM index')
    index = json.loads(raw)
    base = root.resolve()

    def read(name):
        path = root / split / name
        if path.is_symlink() or not path.resolve().is_relative_to(base):
            raise ValueError('Unexpected input path')
        size, tag = index[split + '/' + name]
        buf = path.read_bytes()
        if len(buf) != size or md5(buf).hexdigest() != tag:
            raise ValueError('Unexpected BodyM file contents')
        return buf

    def table(name):
        return csv.DictReader(StringIO(read(name).decode('utf-8-sig')))

    def mask(name):
        image = cv2.imdecode(np.frombuffer(read(name), np.uint8), cv2.IMREAD_UNCHANGED)
        profile = silhouette.profile(image)
        return sha256(image).digest(), profile

    def pair(photo):
        return mask('mask/' + photo + '.png'), mask('mask_left/' + photo + '.png')

    entries = [(r['photo_id'], r['subject_id']) for r in table('subject_to_photo_map.csv')]
    people = {p for _, p in entries}
    if (len(entries) != count or len({k for k, _ in entries}) != count or len(people) != persons
            or people & train_ids or any(not p or not re.fullmatch(r'[A-Za-z0-9_.-]+', k)
                                       for k, p in entries)):
        raise ValueError('Unexpected BodyM grouping or overlap with training')
    labels = _labels(table('measurements.csv'), people)
    with ThreadPoolExecutor(jobs) as pool:
        rows = list(pool.map(pair, [k for k, _ in entries]))
    fronts, counts, pixels = _group(entries, rows, train_pixels)
    # A deterministic, label-independent order for inner participant folds.
    order = sorted(fronts, key=lambda p: sha256(('bodym-v8/' + p).encode()).digest())
    groups = [(np.stack(list(fronts[p].values())), labels[p]) for p in order]
    info = dict(source_people=persons, source_pairs=count, pair_counts=counts, people=len(groups),
                front_masks=sum(len(x) for x, _ in groups))
    return groups, info, people, pixels


def _prepare(groups):
    if len(groups) < 2:
        raise ValueError('Too few people')
    x = np.concatenate([a for a, _ in groups])
    y = np.stack([b for _, b in groups])
    counts = np.array([len(a) for a, _ in groups])
    if (x.shape != (counts.sum(), INPUTS) or y.shape != (len(groups), OUTPUTS)
            or counts.min() < 1 or not np.isfinite(x).all() or not np.isfinite(y).all()
            or x.min() <= 0 or y.min() <= 0):
        raise ValueError('Invalid training arrays')
    owner = np.repeat(np.arange(len(groups)), counts)
    w = 1 / (len(groups) * counts[owner])
    center = w @ x
    scale = np.sqrt(w @ (x-center)**2)
    scale[scale < 1e-8] = 1.
    log_y = np.log(y)
    offset = log_y.mean(0)
    sd = log_y.std(0)
    sd[sd < 1e-8] = 1.
    model = dict(schema=SCHEMA, fields=list(FIELDS), source='BodyM/train', people=len(groups),
                 front_masks=len(x), center=center, scale=scale, offset=offset, sd=sd)
    return model, (x-center)/scale, ((log_y-offset)/sd)[owner], w


def _blocks(params):
    a = INPUTS * HIDDEN
    b = a + HIDDEN
    c = b + HIDDEN * OUTPUTS
    return params[:a].reshape(INPUTS, HIDDEN), params[a:b], params[b:c].reshape(HIDDEN, OUTPUTS), params[c:]


def _loss(params, z, y, w, penalty):
    front, bias, heads, base = _blocks(params)
    hidden = np.tanh(z @ front + bias)
    residual = hidden @ heads + base - y
    grad = residual * w[:, None]
    delta = (grad @ heads.T) * (1-hidden**2)
    error = (grad*residual).sum() + penalty * params.dot(params)
    derivative = np.concatenate([(z.T @ delta).ravel(), delta.sum(0),
                                 (hidden.T @ grad).ravel(), grad.sum(0)])
    return float(error)/2, derivative + penalty*params


def fit(groups, penalty, *, linear=False):
    """Fit standardized log ratios so every task has comparable weight."""
    m, z, y, w = _prepare(groups)
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError('Invalid penalty')
    m.update(penalty=penalty)
    if linear:
        m.update(kind='ridge', coef=np.linalg.solve((z.T*w) @ z + penalty*np.eye(INPUTS),
                                                    (z.T*w) @ y))
        return m
    from scipy.optimize import minimize
    rng = np.random.default_rng(SEED)
    initial = np.concatenate([rng.normal(0, INPUTS**-.5, INPUTS*HIDDEN), np.zeros(HIDDEN),
                              rng.normal(0, HIDDEN**-.5, HIDDEN*OUTPUTS), np.zeros(OUTPUTS)])
    result = minimize(_loss, initial, args=(z, y, w, penalty), jac=True, method='L-BFGS-B',
                      options=dict(maxiter=5000, ftol=1e-8, gtol=1e-5, maxcor=20))
    if not result.success:
        raise ValueError('Optimization failed')
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise ValueError('Nonfinite fit')
    front, bias, heads, base = _blocks(result.x)
    m.update(kind='shared_tanh', front=front, bias=bias, heads=heads, base=base,
             iterations=int(result.nit), converged=bool(result.success))
    return m


def encode(model, widths):
    """Convert one or several frontal band vectors to three positive shape features."""
    x = np.asarray(widths)
    if (x.ndim not in (1, 2) or x.shape[-1] != INPUTS or x.dtype.kind not in 'fiu'
            or not np.isfinite(x).all() or np.any(x <= 0)):
        raise ValueError('Expected 24 positive frontal widths')
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        z = (x-model['center']) / model['scale']
        if model['kind'] == 'ridge':
            pred = z @ model['coef']
        elif model['kind'] == 'shared_tanh':
            pred = np.tanh(z @ model['front'] + model['bias']) @ model['heads'] + model['base']
        else:
            raise ValueError('Unexpected model type')
        out = np.exp(pred * model['sd'] + model['offset'])
    if not np.isfinite(z).all() or not np.isfinite(out).all() or np.any(out <= 0):
        raise ValueError('Invalid shape feature')
    return out


def load(path=WEIGHTS):
    m = json.loads(Path(path).read_text())
    if (not isinstance(m, dict) or m.get('schema') != SCHEMA or m.get('source') != 'BodyM/train'
            or m.get('fields') != list(FIELDS) or m.get('kind') != 'shared_tanh'
            or m.get('converged') is not True or type(m.get('iterations')) is not int
            or not 1 <= m['iterations'] <= 5000
            or m.get('penalty') not in PENALTIES or type(m.get('people')) is not int
            or type(m.get('front_masks')) is not int or not 40 <= m['people'] <= 2018
            or not m['people'] <= m['front_masks'] <= 6134):
        raise ValueError('Incompatible BodyM encoder')
    shapes = dict(center=(INPUTS,), scale=(INPUTS,), offset=(OUTPUTS,), sd=(OUTPUTS,),
                  front=(INPUTS, HIDDEN), bias=(HIDDEN,), heads=(HIDDEN, OUTPUTS), base=(OUTPUTS,))
    for key, shape in shapes.items():
        v = np.asarray(m.get(key))
        if (v.shape != shape or v.dtype.kind not in 'fiu' or not np.isfinite(v).all()
                or (key in ('center', 'scale', 'sd') and np.any(v <= 0))):
            raise ValueError('Invalid model parameter')
        m[key] = v.astype(float)
    encode(m, m['center'])
    return m


def losses(model, groups):
    n = np.array([len(x) for x, _ in groups])
    starts = np.r_[0, np.cumsum(n)[:-1]]
    y = np.stack([target for _, target in groups])
    pred = encode(model, np.concatenate([x for x, _ in groups]))
    e = abs(pred - np.repeat(y, n, axis=0))
    return np.add.reduceat(e, starts, axis=0)/n[:, None]


def select(groups, linear):
    grid = RIDGE if linear else PENALTIES
    scores = np.zeros(len(grid))
    for fold in range(FOLDS):
        train = [g for i, g in enumerate(groups) if i % FOLDS != fold]
        valid = [g for i, g in enumerate(groups) if i % FOLDS == fold]
        for j, penalty in enumerate(grid):
            model = fit(train, penalty, linear=linear)
            scores[j] += losses(model, valid).mean(1).sum()
    scores /= len(groups)
    return fit(groups, grid[int(scores.argmin())], linear=linear), dict(
        penalties=list(grid), validation_mae=scores.tolist(), folds=FOLDS)


def evaluate(groups, model, linear, mean):
    if len(groups) < 40:
        raise ValueError('Insufficient test coverage')
    truth = np.stack([y for _, y in groups])
    values = {'training_mean': abs(truth-mean), 'ridge': losses(linear, groups),
              'shared': losses(model, groups)}
    def summarize(x):
        return dict(zip(FIELDS, x.mean(0).tolist()), average=float(x.mean()))
    result = {name: summarize(x) for name, x in values.items()}
    for ref in ('training_mean', 'ridge'):
        change = values['shared']-values[ref]
        result['shared_minus_'+ref] = dict(
            **{key: silhouette.interval(v) for key, v in zip(FIELDS, change.T)},
            average=silhouette.interval(change.mean(1)))
    return result


def study(root, jobs):
    train, info, ids, pixels = read_split(root, 'train', jobs)
    mean = np.stack([y for _, y in train]).mean(0)
    print('Eligible BodyM training subjects:', len(train), flush=True)
    model, selection = select(train, False)
    linear, baseline = select(train, True)
    info.update(selection=selection, ridge_selection=baseline,
                shared_penalty=model['penalty'], ridge_penalty=linear['penalty'],
                iterations=model['iterations'], converged=model['converged'])
    result = dict(train=info, fields=list(FIELDS), units='absolute error in circumference / height',
                  scope='BodyM frontal mask geometry only. No body-fat measurements.')
    tests = []
    for name in ('testA', 'testB'):
        groups, summary, people, _ = read_split(root, name, jobs, ids, pixels)
        tests.append(people)
        result[name] = dict(**summary, mae=evaluate(groups, model, linear, mean))
    result['shared_test_subject_keys'] = len(tests[0] & tests[1])
    return model, result


def save(out, model, result):
    out.mkdir(parents=True, exist_ok=True)
    weights = {key: (v.tolist() if isinstance(v, np.ndarray) else v) for key, v in model.items()}
    for name, data in (('weights', weights), ('study', result)):
        (out / ('bodym_' + name + '.json')).write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    os.umask(0o077)
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--source', type=Path, default=silhouette.SOURCE)
    arg.add_argument('--out', type=Path, default=WEIGHTS.parent)
    arg.add_argument('--jobs', type=int, default=2)
    opt = arg.parse_args()
    cv2.setNumThreads(1)
    try:
        save(opt.out, *study(opt.source, opt.jobs))
        print('BodyM multi-task study completed')
    except (ValueError, KeyError, OSError, cv2.error):
        arg.exit(2, 'Study failed. Check splits, labels, mask versions and output path.\n')
