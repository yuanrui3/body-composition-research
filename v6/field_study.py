"""Offline crop and lighting stress study on the original matched adults."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

import anatomy
import field
import field_metrics
import media
import studio
from extract import extract

_POSE = None


def detector():
    global _POSE
    if _POSE is None:
        cv2.setNumThreads(1)
        _POSE = media.make_pose()
    return _POSE


def select(item):
    """Choose exactly the original photo arm and preserve a fixed-time control."""
    _, path, stem = item
    views, best, first, rank = [], None, None, -1
    for rgb in media.frames(path):
        if rgb.shape != (540, 960, 3):
            raise ValueError('Unexpected source frame dimensions')
        if first is None:
            first = rgb
        view = anatomy.assess(media.observe(rgb, detector()))
        views.append(view)
        if view['accepted'] and view['quality'] > rank:
            best, rank = rgb, view['quality']
    profiles, qc = anatomy.pool(views)
    if 'photo' not in profiles:
        raise ValueError('Could not reproduce the complete selected-frame cohort')
    with stem.with_suffix('.npz').open('xb') as out:
        np.savez(out, selected=best, first=first, original=profiles['photo'], index=qc['best_frame'])
    return qc['sampled'], qc['usable']


def matched(source, cache):
    data = studio.cohort(source)
    items = [item for item in studio.listing(cache, source) if item[0] in data]
    if len(items) != 106 or len(data) != 106 or any(row['age'] < 18 for row in data.values()):
        raise ValueError('Unexpected matched cohort')
    return items


def prepare(items, jobs):
    total = usable = 0
    with ProcessPoolExecutor(jobs) as pool:
        for i, (n, good) in enumerate(pool.map(select, items), 1):
            total += n
            usable += good
            if i % 20 == 0:
                print('Selected frames for', i, 'adults', flush=True)
    print('Sampled', total, 'usable', usable, flush=True)


def native_portrait(path, index):
    """Use the original 4K frame. Crop the same field of view before downsampling."""
    filt = f'fps={media.FPS},select=eq(n\\,{index}),crop=960:1280:1440:336'
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-threads', '2',
           '-filter_threads', '1', '-protocol_whitelist', 'file,pipe',
           '-i', str(path.resolve()), '-map', '0:v:0', '-vf', filt,
           '-frames:v', '1', '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1']
    raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
    if len(raw) != 960 * 1280 * 3:
        raise ValueError('Missing native frame')
    im = Image.frombytes('RGB', (960, 1280), raw)
    im.thumbnail((media.MAX_EDGE, media.MAX_EDGE))
    return np.asarray(im)


def conditions(selected, first):
    """Fixed windows, no detector-based recentering, padding or synthesis of edges."""
    yield 'selected', selected
    yield 'first_frame', first
    yield 'full_height_portrait', selected[:, 278:683]
    yield 'loose_portrait', selected[30:462, 318:642]
    portrait = selected[84:404, 360:600]
    yield 'portrait', portrait
    yield 'tight', selected[120:360, 390:570]
    yield 'light_jpeg', shade(portrait)
    yield 'cut_hips_control', selected[50:250, 360:600]


def shade(portrait):
    ramp = np.linspace(.45, 1.15, portrait.shape[1])[None, :, None]
    dim = np.rint(np.clip(portrait * ramp, 0, 255)).astype(np.uint8)
    ok, encoded = cv2.imencode('.jpg', dim[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 50])
    if not ok:
        raise ValueError('JPEG stress encoding failed')
    return cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def inspect(rgb):
    primary, candidate = field.inspect(rgb, detector())
    return dict(single=primary.get('widths'), repeatable=candidate.get('widths'),
                reasons=candidate['reasons'])


def measure(item):
    with np.load(item[2].with_suffix('.npz'), allow_pickle=False) as data:
        out = {name: inspect(rgb) for name, rgb in conditions(data['selected'], data['first'])}
        np.testing.assert_allclose(out['selected']['single'], data['original'], atol=1e-6, rtol=0)
        native = native_portrait(item[1], int(data['index']))
        out.update(native_portrait=inspect(native), native_light_jpeg=inspect(shade(native)))
    return out


def collect(items, jobs):
    rows = {}
    with ProcessPoolExecutor(jobs) as pool:
        for i, (item, row) in enumerate(zip(items, pool.map(measure, items)), 1):
            rows[item[0]] = row
            if i % 20 == 0:
                print('Stress-tested', i, 'adults', flush=True)
    return rows




def summarize(data, rows):
    if rows.keys() != data.keys():
        raise ValueError('Mismatched persons')
    ids = list(data)
    y = [data[k]['fat'] for k in ids]
    original = [rows[k]['selected']['single'] for k in ids]
    baseline = field_metrics.evaluate(ids, y, original)
    source = Path(__file__).parent/'results'/'evidence.json'
    expected = json.loads(source.read_text())['models']['photo']
    if (abs(baseline['cv']['mae'] - expected['cv']['mae']) > .005
            or baseline['supported_n'] != expected['supported_n']):
        raise ValueError('Selected-frame baseline changed')
    report = dict(
        scope='Movement_NoFace studio frames and controlled changes only. Tanita MC-980 BIA.',
        units='Percentage points. Bias is prediction minus BIA. Negative MAE change favors candidate.',
        design='Original five participant folds assigned before rejection. Range bounds from training only.',
        cv='Refit on the repeatable profiles in each condition. Training mean uses the same people.',
        frozen_studio='Train on original frames, compare changed vs original inputs on identical held-out people.',
        single_size_shift='Same original single-size pipeline before and after the image change.',
        refit_vs_single='Refit repeatable and single-size models on their intersection in each condition.',
        intervals='4,000 paired bootstrap draws of fixed held-out errors. Exploratory comparisons.',
        scales_percent=list(field.SCALES), baseline=baseline, conditions={})
    for name in rows[ids[0]]:
        obs = [rows[k][name] for k in ids]
        single = [r['single'] for r in obs]
        profiles = [r['repeatable'] for r in obs]
        stats = field_metrics.evaluate(ids, y, profiles, original=original, single=single)
        if name != 'selected':
            control = field_metrics.evaluate(ids, y, single, original=original)
            if 'frozen_studio' in control:
                stats['single_size_shift'] = control['frozen_studio']
        stats.update(single_n=sum(p is not None for p in single),
                     recovered=sum(a is None and b is not None for a, b in zip(single, profiles)),
                     lost=sum(a is not None and b is None for a, b in zip(single, profiles)),
                     rejections=dict(Counter(c for r in obs for c in r['reasons'])))
        report['conditions'][name] = stats
    return report


def run(source, jobs):
    with TemporaryDirectory() as temp:
        cache = Path(temp)
        extract(source/'Movement_NoFace.rar', cache/'movies')
        items = matched(source, cache)
        prepare(items, jobs)
        rows = collect(items, jobs)
    result = summarize(studio.cohort(source), rows)
    return result


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    try:
        result = run(args.source, args.jobs)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    except (OSError, ValueError, RuntimeError, AssertionError, subprocess.SubprocessError,
            cv2.error, Image.DecompressionBombError):
        parser.exit(2, 'Study failed. Check the archive, workbooks, decoder, detector and output path.\n')
