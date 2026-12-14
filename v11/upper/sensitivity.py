"""Paired alternative widths after the primary geometry audit. No supervision."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import argparse
import os

import cv2
import numpy as np

from measure import external_paths, windows, measure, field_study, media


def process(pair):
    kind, path = pair
    pose = field_study.detector()
    if kind == 'studio':
        with np.load(path, allow_pickle=False) as file:
            return {name: measure(rgb, pose, mass=True)
                    for name, rgb in windows(file['first'], file['selected']).items()}
    rgb = media.photo(path)
    row = measure(rgb, pose, mass=True)
    if row['features'] is not None:
        small = cv2.resize(rgb, None, fx=.97, fy=.97, interpolation=cv2.INTER_AREA)
        other = measure(small, pose, mass=True)['features']
        row['repeated'] = other is not None
        if other is not None:
            row['repeat_max_shift'] = float(np.max(np.abs(np.array(other)-row['features'])))
    return row


if __name__ == '__main__':
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache', type=Path)
    p.add_argument('--jobs', type=int, default=3)
    args = p.parse_args()
    groups = dict(studio=sorted((args.cache/'frames').glob('*.npz')), **external_paths())
    if list(map(len, groups.values())) != [106,299]:
        raise ValueError('Wrong photo count')
    rows = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for group, paths in groups.items():
            rows[group] = list(pool.map(process, [(group, path) for path in paths]))
            view = [r['primary'] if group == 'studio' else r for r in rows[group]]
            print(group, len(view), sum(r['reason'] == 'ok' for r in view), flush=True)
    (args.cache/'mass.json').write_text(json.dumps(rows, allow_nan=False))
