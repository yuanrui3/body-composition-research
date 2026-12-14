"""Stage aligned local video observations for reproducible private evaluation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import os
from pathlib import Path

import cv2
import numpy as np

import media

_pose = None


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def capture(item):
    global _pose
    _, path, stem = item
    cv2.setNumThreads(1)
    if _pose is None:
        _pose = media.make_pose()
    observations = [media.observe(rgb, _pose) for rgb in media.frames(path)]
    indices = [i for i, obs in enumerate(observations) if 'error' not in obs]
    samples = {key: np.stack([observations[i][key] for i in indices])
               for key in observations[indices[0]]} if indices else {}
    with stem.with_suffix('.npz').open('xb') as stream:
        np.savez(stream, **samples, indices=np.array(indices, int),
                 errors=[obs.get('error', '') for obs in observations],
                 source=digest(path), pipeline=digest(Path(media.__file__)))
    return len(observations)


def read(item):
    _, path, stem = item
    with np.load(stem.with_suffix('.npz'), allow_pickle=False) as data:
        if data['source'].item() != digest(path) or data['pipeline'].item() != digest(Path(media.__file__)):
            raise ValueError('Video or preprocessing changed')
        errors, indices = data['errors'], data['indices']
        rows = [dict(error=str(e)) if e else None for e in errors]
        if np.flatnonzero(errors == '').tolist() != indices.tolist():
            raise ValueError('Misaligned observations')
        values = {k: data[k] for k in data.files if k not in ('errors', 'indices', 'source', 'pipeline')}
        for j, i in enumerate(indices):
            rows[i] = {k: a[j] if a[j].ndim else a[j].item() for k, a in values.items()}
    return rows


def run(source, cache, jobs):
    from studio import listing
    items = listing(cache, source)
    total = 0
    with ProcessPoolExecutor(jobs) as pool:
        for i, count in enumerate(pool.map(capture, items), 1):
            total += count
            if i % 10 == 0:
                print('Studio clips', i, '/', len(items), 'sampled frames', total, flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('cache', type=Path)
    p.add_argument('--jobs', type=int, default=2)
    args = p.parse_args()
    run(args.source, args.cache, args.jobs)
