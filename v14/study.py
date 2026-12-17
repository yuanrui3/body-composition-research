"""Evaluate age, recorded sex, height and weight with and without v13 shape."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from . import evaluation, models, stability
from v13 import study as earlier, observations as obs, evaluation as ev, shape

OUT = Path(__file__).resolve().parent/'results'


def aligned_records(source, y, sex):
    cohort = ev.trial10.capture.studio.cohort(source)
    keys = sorted(cohort, key=lambda k: sha256(('paired3/'+k).encode()).digest())
    raw = np.array([[cohort[k][f] for f in ('age', 'female', 'h', 'w')] for k in keys], float)
    if (raw.shape != (106, 4) or not np.array_equal(y, [cohort[k]['fat'] for k in keys])
            or not np.array_equal(sex, raw[:, 1])):
        raise ValueError('Reference or recorded sex differs from v10')
    models.design(raw)
    return raw


def verify_records(report):
    evidence = json.loads((obs.ROOT/'v6/results/evidence.json').read_text())
    control = evidence['comparisons']['meta_photo vs meta']
    old = control['baseline_error']
    full = report['full']['all']
    now = full['scores']['records']
    if (full['n'] != old['n'] or abs(now['mae']-old['mae']) > 1e-9
            or abs(now['bias']-old['bias']['mean']) > 1e-9
            or report['coverage']['records']['all'] != control['supported_common']['baseline_n']):
        raise ValueError('Records baseline failed to reproduce')


def verify_shape(base, features, qc):
    reference = json.loads((earlier.OUT/'geometry.json').read_text())
    if (qc['mesh_count'] != 106 or qc['frames'] != reference['frames']
            or not np.allclose(qc['median_diameters'], reference['median_diameters'],
                               rtol=0, atol=1e-9)):
        raise ValueError('Reconstruction differs from v13')
    previous = json.loads((earlier.OUT/'study.json').read_text())
    now, _ = ev.evaluate_cached(base, dict(canonical=features))
    for panel in ('all_supported', 'shape_used'):
        for group, _ in ev.stats.GROUPS:
            a, b = [r['variants']['canonical'][panel][group] for r in (previous, now)]
            if (a['n'] != b['n'] or any(abs(a['scores']['v13'][k]-v) > 1e-9
                                         for k, v in b['scores']['v13'].items())):
                raise ValueError('v13 estimates failed to reproduce')


def run(data, source, out=OUT):
    obs.validate(data)
    y, sex = ev.trial10.labels(source)
    raw = aligned_records(source, y, sex)
    inputs, _, qc = earlier.geometry(data, sex)
    print('Reconstructed', qc['mesh_count'], 'adults. Refitting frozen v10 procedure.', flush=True)
    base = ev.prepare([r['strong'] for r in data], y, sex)
    verify_shape(base, inputs['canonical'], qc)
    report, direct, matched = evaluation.evaluate(base, raw, inputs)
    verify_records(report)
    print('Verified records, v10 and v13. Checking sensitivity across 50 splits.', flush=True)
    report['stability'] = stability.run(direct['records'], inputs['canonical'], y, sex, matched)
    report['refits'] = stability.refits(direct['records'], inputs['canonical'], y, sex, matched)
    # Only after every held-out comparison, fit the two direct models for research use.
    common = dict(schema=models.SCHEMA, reference=earlier.REFERENCE, research_only=True,
                  field_validated=False, penalty=.03, adults=len(y))
    fits = {k: models.fit(direct[k], y) for k in models.COLUMNS}
    for k, m in fits.items():
        models.validate(m, k)
    artifact = dict(common, fields=list(models.FIELDS), columns=models.COLUMNS,
                    levels=shape.LEVELS.tolist(), models=fits)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    earlier.write(out/'weights.json', artifact)
    report.update(common, records_reproduced=True, v10_reproduced=True, v13_reproduced=True,
                  v10_sha256=base.digest, weights_sha256=sha256((out/'weights.json').read_bytes()).hexdigest(),
                  bootstrap=ev.stats.N_RESAMPLES, folds=5, frames=sum(qc['frames'].values()),
                  primary='matched/women/change', contrasts=['v14_minus_records', 'v14_minus_v10'])
    earlier.write(out/'study.json', report)
    print('Saved aggregate comparisons and research weights.', flush=True)
    return report


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--cache', type=Path, help='Optional private v13 observation cache')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    data = json.loads(args.cache.read_text()) if args.cache else obs.collect(args.source, args.jobs)
    run(data, args.source, args.out)
