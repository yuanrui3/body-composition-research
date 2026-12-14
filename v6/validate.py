"""Rebuild v5, fit v6, and export aggregate evidence from the original local cohort."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np

import anatomy
import benchmark
import capture
import media
import paired
import studio
import tables

from extract import extract
from vein_learn import WEIGHTS, SCHEMA

ROOT = Path(__file__).resolve().parent


def measure(item):
    cv2.setNumThreads(1)
    views = [anatomy.assess(obs) for obs in capture.read(item)]
    return anatomy.pool(views)


def coverage(checks):
    def counts(k):
        total = Counter()
        for row in checks:
            total.update(row[k])
        return dict(total.most_common())

    return dict(clips=len(checks), sampled=sum(x['sampled'] for x in checks),
                usable=sum(x['usable'] for x in checks),
                selected=sum('best_frame' in x for x in checks),
                videos=sum(not x['reasons'] for x in checks),
                frame_rejections=counts('frame_rejections'), frame_warnings=counts('frame_warnings'),
                clip_rejections=counts('reasons'))


def historical_check(report):
    original = json.loads((ROOT/'studio/fusion.json').read_text())['comparisons']
    crop = json.loads((ROOT/'legacy5/results.json').read_text())['bia_pp']['mae_and_errors']['crop']
    result = {}
    for key, expected in [('v5', original['shape']['candidate_error']),
                          ('meta_v5', original['meta_shape']['candidate_error']), ('v5_crop', crop)]:
        current = report['models'][key]['cv']
        if current['n'] != expected['n'] or abs(current['mae']-expected['mae']) > .005:
            raise ValueError('v5 reproduction mismatch, inspect decoder and cohort')
        result[key] = dict(historical_mae=expected['mae'], replay_mae=current['mae'])
    return result


def check_index(items, rows, audit):
    if (len(items) != 120 or len(rows) != len(items) or audit['unique_clips'] != len(items)
            or set(rows) != {key for key, _, _ in items}):
        raise ValueError('Unexpected clip index')
    if (audit['vessel_sha256'] != capture.digest(WEIGHTS) or audit['vessel_schema'] != SCHEMA
            or any(set(row) - {'v5', 'v5_crop', 'vein_score', 'muscle_score'}
                   for row in rows.values())):
        raise ValueError('Mismatched historical inputs')


def study(source, cache, jobs, history):
    items = studio.listing(cache, source)
    rows, audit = history
    check_index(items, rows, audit)
    checks = {}
    with ProcessPoolExecutor(jobs) as pool:
        for i, ((key, _, _), (profiles, qc)) in enumerate(zip(items, pool.map(measure, items)), 1):
            rows[key].update(profiles)
            checks[key] = qc
            if i % 30 == 0:
                print('Measured', i, 'of', len(items), flush=True)
    # Join adult outcomes only after view rejection, ranking and pooling are final.
    data = studio.cohort(source)
    if len(data) != 106 or any(d['age'] < 18 for d in data.values()) or not data.keys() <= rows.keys():
        raise ValueError('Unexpected matched adult cohort')
    report, weights = paired.study(data, rows)
    report['historical_replay'] = historical_check(report)
    report['benchmark_all_clips'] = audit
    report['video_coverage'] = dict(all=coverage(list(checks.values())),
                                    matched=coverage([checks[k] for k in data]))
    report['implementation'] = dict(
        python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__,
        ffmpeg=subprocess.check_output(['ffmpeg', '-version'], text=True).splitlines()[0],
        sample_fps=media.FPS, seconds_limit=media.SECONDS, max_edge=media.MAX_EDGE,
        grid_unit=media.UNIT, alignment='shoulder midpoint to hip midpoint',
        band_rows=[(int(g[0]), int(g[-1])) for g in np.split(anatomy.ROWS, 6)],
        scale='projected shoulder joint span', min_video_views=anatomy.MIN_VIEWS,
        sha256={name: capture.digest(ROOT/name) for name in
                ['localpose.py', 'detector.onnx', 'media.py', 'anatomy.py', 'paired.py',
                 'benchmark.py', 'capture.py', 'fusion.py', 'vein_learn.py', 'muscle.py']})
    if set(weights['models']) != {'photo', 'video', 'meta_video', 'meta_photo'}:
        raise ValueError('Insufficient training coverage for the fixed studio study')
    return report, weights


def save(out, report, weights):
    serialized = {key: json.dumps(obj, indent=2, allow_nan=False)+'\n'
                  for key, obj in [('evidence.json', report), ('weights.json', weights)]}
    serialized['tables.md'] = tables.render(report)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        for name, content in serialized.items():
            (Path(tmp)/name).write_text(content)
        for name in serialized:
            (Path(tmp)/name).replace(out/name)
    print('Video coverage', report['video_coverage']['all'])
    for key, rec in report['models'].items():
        print(key, 'eligible', rec['n'], 'MAE', round(rec['cv']['mae'], 3),
              'in range', rec['supported_n'])


def run(source, out, jobs, cached=None):
    if cached is not None:
        history = json.loads((cached/'historical.json').read_text())
        save(out, *study(source, cached, jobs, history))
        return
    # The private directory is unique to this invocation. Never clean a supplied cache.
    with TemporaryDirectory(prefix='torso-studio-') as temp:
        cache = Path(temp)
        extract(source/'Movement_NoFace.rar', cache/'movies')
        history = benchmark.baseline(source, cache, jobs)
        capture.run(source, cache, jobs)
        save(out, *study(source, cache, jobs, history))


if __name__ == '__main__':
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path, help='Local source folder with both workbooks and Movement_NoFace.rar')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--jobs', type=int, default=2, choices=range(1, 9))
    p.add_argument('--from-cache', type=Path, help='Only for a trusted matching benchmark.py and capture.py run')
    args = p.parse_args()
    run(args.source, args.out, args.jobs, args.from_cache)
