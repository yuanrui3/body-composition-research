"""Compare two optical scores against the fixed studio clothing model on paired BIA data."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import tempfile

import numpy as np

import fusion
import muscle
import vascular

# v5 modules use their original local import names.
sys.path.append(str(Path(__file__).resolve().parent / 'legacy5'))
from alternative import clothing
from decode import arrays, listing, provenance
from details import patches
from evaluate import cohort
from torso import crop_frames, observations


def extract(job):
    key, path, stem, native, learned = job
    if learned:
        from vein_learn import features as vessel_features
    else:
        vessel_features = vascular.features
    rgb, hi = arrays(stem)
    meta = json.loads(stem.with_suffix('.json').read_text())
    if provenance(key, path, stem, (rgb, hi)) != meta:
        raise ValueError('Invalid cache entry')
    im = crop_frames(rgb)
    obs = observations(im)
    widths = clothing(im, obs)
    if widths is None:
        return key, None, Counter()
    row = dict(zip(fusion.SHAPE, widths))
    counts = Counter()
    scores = {'vein_score': [], 'muscle_score': []}
    for frame, patch in patches(obs, hi, native=native):
        if native:
            counts['width_' + str(patch.shape[1])] += 1
            counts['height_' + str(patch.shape[0])] += 1
        counts['patches'] += 1
        v = vessel_features(patch)
        m = muscle.features(patch, region='arm')
        if v['reason']:
            counts['vascular_reject_' + v['reason']] += 1
        if m['quality']['reason']:
            counts['muscle_reject_' + m['quality']['reason']] += 1
        for caution in m['quality']['warnings']:
            counts['muscle_warning_' + caution] += 1
        for name, value in [('vein_score', v['vein_score']), ('muscle_score', m['muscle_score'])]:
            if value is not None:
                scores[name].append((frame, value))
                counts['accepted_' + name] += 1
    for name, values in scores.items():
        if len(values) >= 3 and len({i for i, _ in values}) >= 2:
            row[name] = float(np.median([v for _, v in values]))
    return key, row, counts


def compare(csv_path, patch_qc):
    data, source = fusion.read_csv(csv_path)
    results, weights = fusion.study(data, source, metadata='yes')
    results['patch_qc'] = dict(patch_qc)
    # Archive all evaluated ablations for reproducibility, outside the inference map.
    weights['ablation_models'] = {}
    for label, test in results['comparisons'].items():
        if '+' not in label or test['status'] != 'evaluated':
            continue
        fields = test['candidate']
        rows = [d for d in data.values() if set(fields) <= d.keys() and 'reference_pct' in d]
        if len(rows) != test['n']:
            raise ValueError('Mismatched analysis set')
        x = np.array([fusion.design(d, fields) for d in rows])
        y = np.array([d['reference_pct'] for d in rows])
        weights['ablation_models'][label] = dict(fusion.fit(x, y, fields),
                                                 cv=test['candidate_error'],
                                                 mode='offline comparison only')
    return results, weights


def run(source, cache, out, jobs, native=False, learned=False):
    if learned:
        from vein_learn import WEIGHTS, SCHEMA
        import hashlib
        digest = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    data = cohort(source)
    items = [(*item, native, learned) for item in listing(cache, source) if item[0] in data]
    fields = ('cohort', *fusion.BASE, *fusion.SHAPE, *fusion.META, *fusion.CUES)
    qc = Counter()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'paired.csv'
        with path.open('w', newline='') as stream, ProcessPoolExecutor(jobs) as pool:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for i, (key, row, counts) in enumerate(pool.map(extract, items), 1):
                if row is None:
                    row = {}
                qc.update(counts)
                r = data[key]
                row.update(cohort='Movement_NoFace', person_id=key,
                           reference_method='Tanita MC-980 BIA', reference_pct=r['fat'],
                           age=r['age'], female=r['female'], height_cm=r['h'], weight_kg=r['w'])
                writer.writerow(row)
                if i % 25 == 0:
                    print('Processed', i, flush=True)
        result, weights = compare(path, qc)
    if native:
        for info in (result, weights):
            info['arm_patch_input'] = 'native centered strip, variable dimensions'
        quality = result['patch_qc']
        for leg in ['width', 'height']:
            bins = [k for k in quality if k.startswith(leg + '_')]
            sizes = [int(k.split('_')[-1]) for k in bins for _ in range(quality.pop(k))]
            if sizes:
                quality[leg + '_px_min_median_max'] = np.quantile(sizes, [0, .5, 1]).tolist()
    if learned:
        if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != digest:
            raise ValueError('Detector weights changed during evaluation')
        for info in (result, weights):
            info['vessel_probe'] = dict(schema=SCHEMA, sha256=digest, diagnostic_only=True)
        for name in list(weights['models']):
            if '+' in name:
                del weights['models'][name]
                result['comparisons'][name]['export'] = False
    out.mkdir(parents=True, exist_ok=True)
    for name, obj in [('fusion', result), ('weights', weights)]:
        (out / (name + '.json')).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    print('Patch quality checks', result['patch_qc'])
    for key, row in result['comparisons'].items():
        if row['status'] == 'evaluated':
            print(key, row['n'], row['candidate_error']['mae'], row['delta_mae'], row.get('add_one_last'))
    print('Inference map', list(weights['models']))


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Directory containing both original workbooks')
    parser.add_argument('cache', type=Path, help='Private output directory from legacy5/decode.py')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--native', action='store_true', help='Preserve native arm strip dimensions at descriptor input')
    parser.add_argument('--learned', action='store_true', help='Evaluate the frozen vessel probe for diagnostic comparisons only')
    args = parser.parse_args()
    run(args.source, args.cache, args.out, args.jobs, args.native, args.learned)
