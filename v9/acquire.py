"""Decode the matched adult studio archive locally. Private image descriptors stay in memory."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import regions
import field
import field_study
import fusion
import media
import studio
from extract import extract


def record(item):
    pose = field_study.detector()
    seen = set()
    frames = []
    for image in media.frames(item[1]):
        if image.shape != (540, 960, 3):
            raise ValueError('Invalid recording dimensions')
        current = {}
        frames.append(current)
        digest = sha256(image).digest()
        if digest in seen:
            continue
        seen.add(digest)
        for kind, rgb in [('full', image), ('crop', image[84:404, 360:600])]:
            sizes = field.sizes(rgb)
            first = media.observe(next(sizes), pose)
            if first.get('error') == 'multiple_people':
                raise ValueError('Ambiguous recording')
            # The same back-view screen, order and crop used in v6/angles_study.py.
            if 'error' in first or first['joints'][11, 0]-first['joints'][12, 0] <= .265:
                break
            current[kind] = regions.measure(rgb, pose, [first]+[media.observe(q, pose) for q in sizes])
    return frames


def dataset(source, jobs):
    data = studio.cohort(source)
    rows = []
    with TemporaryDirectory() as folder:
        cache = Path(folder)
        extract(source/'Movement_NoFace.rar', cache/'movies')
        items = sorted(field_study.matched(source, cache),
                       key=lambda row: sha256(('paired3/'+row[0]).encode()).digest())
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for i, row in enumerate(pool.map(record, items), 1):
                rows.append(row)
                if i % 10 == 0 or i == len(items):
                    print('Measured', i, 'of', len(items), 'adults', flush=True)
    y = np.array([fusion.number('reference_pct', data[row[0]]['fat']) for row in items])
    return rows, y
