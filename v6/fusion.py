"""One-cohort, one-reference, participant-disjoint study of supplied feature scores."""
import argparse
import csv
import hashlib
import itertools
import json
import os
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SHAPE = tuple(f'shape{i}' for i in range(1, 7))
META = ('age', 'female', 'height_cm', 'weight_kg')
CUES = ('vein_score', 'muscle_score', 'face_ratio')
BASE = ('person_id', 'reference_pct', 'reference_method')
MIN_N = 40
REPS = 4000
SCHEMA = 'participant-fusion-6'


def clean(value):
    return '' if value is None else unicodedata.normalize('NFC', str(value).strip())


def number(key, raw):
    value = float(raw)
    valid = (np.isfinite(value)
             and (key != 'reference_pct' or 0 < value < 100)
             and (key != 'female' or value in (0, 1))
             and (key != 'age' or 18 <= value <= 120)
             and (key not in (*SHAPE, 'weight_kg', 'height_cm', 'face_ratio') or value > 0))
    if not valid:
        raise ValueError('Invalid ' + key)
    return value


def read_csv(path, method=None, cohort=None):
    by_id = defaultdict(list)
    sources = set()
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or not set(BASE + SHAPE) <= set(fields):
            raise ValueError('Check CSV headers. Require ' + ', '.join(BASE + SHAPE))
        for raw in reader:
            if None in raw or any(v is None for v in raw.values()):
                raise ValueError('Wrong field count')
            row = {k: clean(v) for k, v in raw.items()}
            name = row.get('cohort', 'unspecified')
            ref = row['reference_method']
            if not name or not ref or not row['person_id']:
                raise ValueError('Missing cohort, method or person ID')
            if (method and ref != method) or (cohort and name != cohort):
                continue
            sources.add((name, ref))
            by_id[row['person_id']].append(row)
    if len(sources) != 1:
        raise ValueError('Select exactly one cohort and reference method')
    data = {}
    for person, rows in by_id.items():
        d = {}
        for k in ('reference_pct', *META, 'group'):
            values = {r[k] if k == 'group' else number(k, r[k]) for r in rows if r.get(k)}
            if len(values) > 1:
                raise ValueError('Conflicting values within one participant for ' + k)
            if values:
                d[k] = values.pop()
        # Shape vectors must be observed together. Other cues may come from separate views.
        shapes = [[number(k, r[k]) for k in SHAPE] for r in rows if all(r[k] for k in SHAPE)]
        if shapes:
            d.update(zip(SHAPE, np.median(shapes, axis=0).tolist()))
        for k in CUES:
            v = [number(k, r[k]) for r in rows if r.get(k)]
            if v:
                d[k] = float(np.median(v))
        data[person] = d
    name, ref = sources.pop()
    return data, dict(cohort=name, reference_method=ref, rows=sum(map(len, by_id.values())))


def design(row, names):
    x = [number(k, row[k]) for k in names]
    if names[:4] == list(META):
        a, s, h, w = x[:4]
        bmi = w / (.01 * h) ** 2
        z = [a, h, w, bmi, bmi**2]
        return [s, *z, *(s * v for v in z), *x[4:]]
    return x


def fit(x, y, fields):
    mu = x.mean(0)
    sd = x.std(0)
    sd[sd < 1e-10] = 1
    z = (x - mu) / sd
    coef = np.linalg.solve(z.T @ z + .03 * len(y) * np.eye(x.shape[1]), z.T @ (y - y.mean()))
    return dict(n=len(y), fields=fields, center=mu.tolist(), scale=sd.tolist(),
                low=x.min(0).tolist(), high=x.max(0).tolist(),
                coef=coef.tolist(), intercept=float(y.mean()))


def apply(model, x):
    return (x - model['center']) / model['scale'] @ model['coef'] + model['intercept']


def predict(weights, row, model='shape'):
    """Score one aggregated person using an explicit supported feature set."""
    if weights.get('schema') != SCHEMA or model not in weights['models']:
        raise ValueError('Model unavailable')
    for key in ('reference_method', 'cohort'):
        if clean(row.get(key)) and clean(row[key]) != weights[key]:
            raise ValueError('Incompatible ' + key)
    m = weights['models'][model]
    if any(not clean(row.get(k)) for k in m['fields']):
        raise ValueError('Missing required predictors')
    x = np.array(design(row, m['fields']))
    if not np.isfinite(x).all() or np.any(x < m['low']) or np.any(x > m['high']):
        raise ValueError('Outside fitted input range')
    val = float(apply(m, x))
    if not 0 < val < 100:
        raise ValueError('Invalid output')
    return val


def interval(values):
    rng = np.random.default_rng(2309)
    boot = np.concatenate([rng.choice(values, (100, len(values))).mean(1)
                           for _ in range(REPS // 100)])
    return dict(mean=float(values.mean()), ci95=np.quantile(boot, [.025, .975]).tolist())


def score(e):
    return dict(n=len(e), mae=float(abs(e).mean()), bias=interval(e),
                p90=float(np.quantile(abs(e), .9)))


def compare(a, b):
    return interval(abs(a) - abs(b))


def coverage(rows):
    counts = Counter(d.get('group') for d in rows)
    return dict(n=len(rows), unreported=counts.pop(None, 0), group_counts=dict(counts))


def study(data, source, metadata='auto'):
    out = dict(source, coverage=coverage(data.values()), comparisons={})
    weights = dict(source, schema=SCHEMA, research_only=True, models={})
    valid = {k: r for k, r in data.items() if all(f in r for f in (*SHAPE, 'reference_pct'))}
    out['eligible'] = coverage(valid.values())
    out['with_metadata'] = coverage([r for r in valid.values() if set(META) <= r.keys()])
    out['with_cue'] = {k: coverage([r for r in valid.values() if k in r]) for k in CUES}
    active = tuple(k for k in CUES if out['with_cue'][k]['n'])
    cases = [c for j in range(len(active) + 1) for c in itertools.combinations(active, j)]
    for base, prefix in [('shape', ()), ('meta_shape', META)]:
        if prefix and metadata == 'no':
            continue
        for cues in cases:
            fields = prefix + SHAPE + cues
            label = '+'.join((base, *cues))
            participants = sorted((k for k in valid if set(fields) <= valid[k].keys()),
                                  key=lambda k: hashlib.sha256(('paired3/' + k).encode()).digest())
            rows = [valid[k] for k in participants]
            c = coverage(rows)
            out['comparisons'][label] = c
            if len(rows) < MIN_N:
                c['status'] = 'insufficient paired people'
                continue
            y = np.array([r['reference_pct'] for r in rows])
            folds = np.arange(len(rows)) % 5
            c['folds'] = np.bincount(folds).tolist()

            def residual(cols):
                if not cols:
                    return np.array([y[folds != f].mean() for f in folds]) - y, None
                x = np.array([design(r, list(cols)) for r in rows])
                p = np.empty(len(rows))
                for fold in range(5):
                    mask = folds == fold
                    p[mask] = apply(fit(x[~mask], y[~mask], list(cols)), x[mask])
                return p - y, x

            baseline = prefix + SHAPE if cues else prefix
            b, _ = residual(baseline)
            e, x = residual(fields)
            c.update(status='evaluated', baseline=list(baseline) or ['training_mean'],
                     candidate=list(fields), baseline_error=score(b), candidate_error=score(e),
                     delta_mae=compare(e, b))
            c['groups'] = {}
            for group, n in c['group_counts'].items():
                if n >= 15:
                    m = np.array([r.get('group') == group for r in rows])
                    c['groups'][group] = dict(baseline=score(b[m]), candidate=score(e[m]),
                                               delta_mae=compare(e[m], b[m]))
            if len(cues) > 1:
                c['add_one_last'] = {k: compare(e, residual(tuple(f for f in fields if f != k))[0])
                                     for k in cues}
            # Only test the full available block for possible research export.
            # Never select the best subset or silently replace a base predictor.
            supported = (cues == active and c['delta_mae']['ci95'][1] < 0 and
                         all(v['ci95'][1] < 0 for v in c.get('add_one_last', {}).values()))
            c['export'] = not cues or supported
            if c['export']:
                weights['models'][label] = dict(fit(x, y, list(fields)), cv=c['candidate_error'],
                                                 experimental_cues=list(cues))
    if metadata == 'yes' and 'meta_shape' not in weights['models']:
        raise ValueError('Insufficient complete metadata')
    return out, weights


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--method')
    p.add_argument('--cohort')
    p.add_argument('--metadata', choices=['auto', 'yes', 'no'], default='auto')
    a = p.parse_args()
    os.umask(0o077)
    result, weights = study(*read_csv(a.csv, a.method, a.cohort), metadata=a.metadata)
    a.out.mkdir(parents=True, exist_ok=True)
    for name, obj in [('fusion', result), ('weights', weights)]:
        (a.out / (name + '.json')).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    print('Eligible people:', result['eligible']['n'], 'Research models:', list(weights['models']))


if __name__ == '__main__':
    main()
