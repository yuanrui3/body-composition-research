"""Recheck numerical feature support on the 97% diagnostic repeat. No ARA predictions."""
from concurrent.futures import ProcessPoolExecutor
import argparse
from pathlib import Path
import os
import cv2
import numpy as np
from analyze import load, save, train_upper, matrix, labels, VIEWS, in_range, HERE
from measure import external_paths, field_study, media, measure


def repeat(job):
    path, rows, mass = job
    rgb = media.photo(path)
    px = cv2.resize(rgb, None, fx=.97, fy=.97, interpolation=cv2.INTER_AREA)
    pose = field_study.detector()
    row = measure(px, pose, mass=mass)
    if 'repeated' in rows and (row['features'] is not None) != rows['repeated']:
        raise ValueError('Resize probe changed')
    return row


def study(cache,source,jobs):
    y,_ = labels(source)
    output = {}
    with ProcessPoolExecutor(jobs) as pool:
        for name in ('connected','area'):
            mass = name == 'area'
            if mass:
                rows = load(cache/'mass.json')
                studio = rows.pop('studio')
            else:
                rows, studio = load(cache/'external.json'),load(cache/'studio.json')['studio']
            data = {k:matrix(studio,k) for k in VIEWS}
            fit = train_upper(data,y,np.ones(len(y),bool))
            group = {}
            for key, paths in external_paths().items():
                tasks = [(p, r, mass) for p,r in zip(paths,rows[key],strict=True)
                         if r['features'] is not None]
                it = iter(pool.map(repeat,tasks))
                both = []
                for r in rows[key]:
                    if r['features'] is None:
                        both.append(False)
                        continue
                    again = next(it)
                    both.append(bool(again['features'] is not None and
                        in_range(np.array(r['features']),fit) and
                        in_range(np.array(again['features']),fit)))
                group[key] = dict(images=len(paths), both_in_feature_range=sum(both))
                if key=='ara':
                    group[key].update(development=sum(both[:150]),held_out=sum(both[150:]))
            output[name] = group
    save(HERE/'repeat.json',output)
    print(output)


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    parser.add_argument('source',type=Path)
    parser.add_argument('--jobs',type=int,default=3)
    a=parser.parse_args()
    study(a.cache,a.source,a.jobs)
