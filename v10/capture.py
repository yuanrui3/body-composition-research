"""Use v9's exact frames and pose detections, with a longer aligned view for the legs."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'v9'))
import regions
import acquire
import field
import field_study
import media
import studio
from extract import extract

BOTTOM = 342


def observe(rgb, pose):
    detection = pose.infer(rgb)
    obs = media.align(rgb, detection, pose.det.ambiguous)
    if 'error' in obs:
        return obs
    joints, prob = detection[:2]
    center = joints[[11, 12], :2].mean(0)
    down = (joints[[23, 24], :2].mean(0)-center)/obs['length']
    rot = np.array([[down[1], -down[0]], [down[0], down[1]]])*media.UNIT/obs['length']
    mat = np.c_[rot, [media.MID, 0]-rot@center]
    size = (media.GRID[0], BOTTOM)
    mask = cv2.warpAffine(prob, mat, size, borderValue=-2)
    obs['extended_mask'] = np.rint(np.clip(mask, -1, 1)*255).astype(np.int16)
    obs['extended_rgb'] = cv2.warpAffine(rgb, mat, size)
    return obs


def measure(image, pose, first=None, *, lower_fn=None):
    if lower_fn is None:
        from lower import consensus
        lower_fn = consensus
    sizes = iter(field.sizes(image))
    initial = next(sizes)
    if first is None:
        first = observe(initial, pose)
    observations = [first]+[observe(q, pose) for q in sizes]
    row = regions.measure(image, pose, observations)
    row['lower'] = lower_fn(observations)
    return row


def record(item, lower_fn=None):
    detector = field_study.detector()
    seen = set()
    frames = []
    for image in media.frames(item[1]):
        if image.shape != (540, 960, 3):
            raise ValueError('Unexpected studio image dimensions')
        current = {}
        frames.append(current)
        digest = sha256(image).digest()
        if digest in seen:
            continue
        seen.add(digest)
        for kind, rgb in [('full', image), ('crop', image[84:404, 360:600])]:
            first = observe(rgb, detector)
            if first.get('error') == 'multiple_people':
                raise ValueError('Ambiguous recording')
            if 'error' in first or first['joints'][11, 0]-first['joints'][12, 0] <= .265:
                break
            current[kind] = measure(rgb, detector, first, lower_fn=lower_fn)
    return frames


def dataset(source, jobs, worker=record):
    rows = []
    with TemporaryDirectory() as temp:
        cache = Path(temp)
        extract(source/'Movement_NoFace.rar', cache/'movies')
        items = sorted(field_study.matched(source, cache),
                       key=lambda x: sha256(('paired3/'+x[0]).encode()).digest())
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for i, row in enumerate(pool.map(worker, items), 1):
                rows.append(row)
                if i % 10 == 0 or i == len(items):
                    print('Measured', i, 'of', len(items), 'adults', flush=True)
    return rows
