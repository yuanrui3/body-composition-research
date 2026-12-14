"""Local, label-blind mask selection for the v11 walking transfer study."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'v6'), str(ROOT/'v9')]
import field_study
import gait_control as gait
import media
from extract import extract


def orientation(shoulders, hips):
    """Signed horizontal spans in the shoulder-to-hip coordinate system."""
    if abs(shoulders) <= .25 and abs(hips) <= .16:
        return 'side'
    if .535 <= shoulders <= 1.05 and .285 <= hips <= .72 and 1.23 <= shoulders/hips <= 2.5:
        return 'front'
    return 'other_view'


def measure(rgb, pose):
    detection = pose.infer(rgb)
    obs = media.align(rgb, detection, pose.det.ambiguous)
    if 'error' in obs:
        return obs['error'], None
    joints, probability, det, conf = detection
    k = obs['joints']
    if min(det, conf, k[[11, 12, 23, 24], 2:].min()) < .72:
        return 'confidence', None
    if obs['upright'] < .95 or obs['length'] < 80:
        return 'lean_or_scale', None
    view = orientation(k[11, 0]-k[12, 0], k[23, 0]-k[24, 0])
    if view == 'other_view':
        return view, None
    mask = (probability >= .5).astype('uint8')
    count, regions, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count <= 1:
        return 'empty_mask', None
    idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    _, top, _, height, _ = stats[idx]
    # Guard against missing feet or a raised hand supplying the top of the mask.
    y = (joints[:, 1]-top)/height
    if not (.12 <= y[[11, 12]].mean() <= .29 and .40 <= y[[23, 24]].mean() <= .61
            and .80 <= y[[27, 28]].mean() <= 1.02 and y[[15, 16]].min() > .07):
        return 'height_check', None
    vector = gait.describe(regions == idx)
    if vector is None:
        return 'mask_check', None
    return view, vector


def clip(path):
    qc = Counter()
    vectors = {'side': [], 'front': []}
    for rgb in media.frames(path):
        if rgb.shape != (540, 960, 3):
            raise ValueError('Unexpected studio frame size')
        kind, x = measure(rgb, field_study.detector())
        qc[kind] += 1
        if x is not None:
            vectors[kind].append(x)
    return qc, {k: np.median(v, axis=0) for k, v in vectors.items() if v}


def collect(source, jobs):
    """One ordered result per matched studio adult, with no labels in the workers."""
    all_qc = Counter()
    rows = {}
    with TemporaryDirectory() as work:
        cache = Path(work)
        extract(source/'Movement_NoFace.rar', cache/'movies')
        items = field_study.matched(source, cache)
        print('Matched studio recordings', len(items), flush=True)
        with ProcessPoolExecutor(jobs) as pool:
            outputs = pool.map(clip, [item[1] for item in items])
            for (key, *_), result in zip(items, outputs, strict=True):
                rows[key] = result
                all_qc.update(result[0])
                if len(rows) % 10 == 0:
                    print('Checked studio recordings', len(rows), flush=True)
    if len(rows) != 106 or sum(all_qc.values()) != 3476:
        raise ValueError('Studio cohort or sampling changed')
    return rows, dict(all_qc)
