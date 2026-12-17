"""Run the offline v12 comparison, preserving the established participant folds."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
from . import anchor, acquire12, pairs

HERE = Path(__file__).resolve().parent
OUT = HERE/'results'
SCHEMA = 'v12-front-side-1'
REFERENCE = 'Tanita MC-980 BIA'


def verify(study):
    previous = json.loads((HERE.parent/'v11/walk/results.json').read_text())
    ref = previous['studio']['local_cv']['all']['scores']['local_torso_hip']
    row = study['pooled']['untrimmed']['all']
    if row['n'] != 106 or any(abs(row['scores']['side'][k]-v)>1e-9 for k,v in ref.items()):
        raise ValueError('Cannot reproduce v11 side control')


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=acquire12.scalar)+'\n')


def run(source, observations, out):
    qc = acquire12.validate(observations)
    frames = [r['frames'] for r in observations]
    y, sex = anchor.trial10.labels(source)
    analysis, fits, side = pairs.evaluate(frames, y, sex)
    verify(analysis)
    print('Reproduced side-view benchmark. Matched two-image panel', flush=True)
    print(json.dumps(analysis['random']['untrimmed']['all']), flush=True)
    addition, adjustment = anchor.evaluate([r['strong'] for r in observations], y, sex, side)
    out.mkdir(exist_ok=True, parents=True)
    models = dict(schema=SCHEMA, reference=REFERENCE, research_only=True, field_validated=False,
                  models=fits, v10_correction=adjustment)
    save(out/'weights.json', models)
    report = dict(schema=SCHEMA, reference=REFERENCE, field_validated=False, adults=len(y),
                  qc=qc, folds=np.bincount(np.arange(len(y)) % 5).tolist(),
                  primary='random/untrimmed/all/change/front_side_minus_two_front',
                  units='percentage points of BIA body fat',
                  geometry_units='percent of silhouette height for held_side_geometry only',
                  bootstrap=pairs.REPS, draws_per_adult=pairs.DRAWS, ridge=pairs.ALPHA,
                  weights_sha256=sha256((out/'weights.json').read_bytes()).hexdigest(),
                  v11_side_reproduced=True, v10=addition, **analysis)
    save(out/'study.json', report)
    print('Saved aggregate comparison and research models.',flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('--jobs', type=int, default=3)
    p.add_argument('--private-cache', type=Path, help='Reuse derived views made by acquire12.py')
    p.add_argument('--out', type=Path, default=OUT)
    a = p.parse_args()
    observations = (json.loads(a.private_cache.read_text()) if a.private_cache
                    else acquire12.collect(a.source, a.jobs))
    run(a.source, observations, a.out)
