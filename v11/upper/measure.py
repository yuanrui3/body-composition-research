"""Collect image features into an ignored private working folder, without BIA readings."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import argparse
import json
import os

import cv2
import numpy as np

from prepare import ROOT
from shoulders import measure
import field_study
import media
import partial


def windows(first, best):
    primary = best[100:270, 380:600]
    return dict(primary=primary, shorter=best[110:246, 385:595],
                portrait=best[84:404, 360:600], displaced=best[100:270, 485:705],
                shadow=field_study.shade(primary), first=first[100:270, 380:600])


def studio_frame(path):
    pose = field_study.detector()
    with np.load(path, allow_pickle=False) as data:
        row = {name: measure(rgb, pose, compare=True)
               for name, rgb in windows(data['first'], data['selected']).items()}
        # Independent audit only, run after measuring. No uncropped landmark enters a fit.
        det = pose.infer(data['selected'])
        low = float(det[0][23:25,1].min())
        row.update(hips_below=low >= 270, hips_below_shorter=low >= 246,
                   same_frame=bool(data['index'] == 0))
    return row


def external_paths():
    return dict(ara=sorted(partial.IMAGES.glob('*.jpg'),
                           key=lambda p: sha256(b'partial-v7/'+p.read_bytes()).digest()))


def external_frame(path):
    pose = field_study.detector()
    rgb = media.photo(path)
    row = measure(rgb, pose, compare=True)
    if row['features'] is not None:
        small = cv2.resize(rgb, None, fx=.97, fy=.97, interpolation=cv2.INTER_AREA)
        again = measure(small, pose)
        other = again['features']
        row['repeated'] = other is not None
        if other is not None:
            row['repeat_max_shift'] = float(np.max(np.abs(np.array(other)-row['features'])))
    return row


def gather(cache, kind, jobs):
    if kind == 'studio':
        groups = dict(studio=sorted((cache/'frames').glob('*.npz')))
        if [p.stem for p in groups['studio']] != [f'{i:03}' for i in range(106)]:
            raise ValueError('Incomplete selection')
        worker = studio_frame
    else:
        groups = external_paths()
        if list(map(len, groups.values())) != [299]:
            raise ValueError('Missing external inputs')
        worker = external_frame
    results = {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for key, paths in groups.items():
            rows = []
            for i, row in enumerate(pool.map(worker, paths), 1):
                rows.append(row)
                if i % 50 == 0:
                    print(key, i, flush=True)
            results[key] = rows
            for mode in (windows_names() if kind == 'studio' else [None]):
                print(key, mode, Counter((r[mode] if mode else r)['reason'] for r in rows), flush=True)
    (cache/f'{kind}.json').write_text(json.dumps(results, allow_nan=False))


def windows_names():
    return ['primary','shorter','portrait','displaced','shadow','first']


if __name__ == '__main__':
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache', type=Path)
    p.add_argument('kind', choices=('studio','external'))
    p.add_argument('--jobs', type=int, default=3)
    args = p.parse_args()
    gather(args.cache, args.kind, args.jobs)
