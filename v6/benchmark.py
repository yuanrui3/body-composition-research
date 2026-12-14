"""Extract the original clothing, silhouette and frozen arm scores in private storage."""
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

# studio imports the historical modules using their original names.
import studio
from decode import arrays, decode_pair, listing
from torso import crop_frames, observations, summarize
from vein_learn import WEIGHTS, SCHEMA


def historical(job):
    key, path, stem = job
    # Bound scratch space to one decode per worker, including native arm patches.
    with TemporaryDirectory(dir=stem.parent) as folder:
        prefix = Path(folder) / 'v5'
        digest = decode_pair(key, path, prefix)
        _, features, qc = studio.extract((key, path, prefix, False, True))
        row = {}
        if features:
            row['v5'] = [float(features[k]) for k in studio.fusion.SHAPE]
            for k in ('vein_score', 'muscle_score'):
                if k in features:
                    row[k] = features[k]
        low, high = arrays(prefix)
        crop = summarize(observations(crop_frames(low)))
        if crop is not None:
            row['v5_crop'] = crop.tolist()
        del low, high
    return digest, row, qc


def baseline(source, cache, jobs):
    items = listing(cache, source)
    sha = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    seen, qc, rows = set(), Counter(), {}
    with ProcessPoolExecutor(jobs) as pool:
        for i, ((key, _, _), (digest, row, counts)) in enumerate(zip(items, pool.map(historical, items)), 1):
            if digest in seen:
                raise ValueError('Duplicate decoded studio clip')
            seen.add(digest)
            rows[key] = row
            qc.update(counts)
            if i % 10 == 0:
                print('Historical comparisons', i, '/', len(items), flush=True)
    if sha != hashlib.sha256(WEIGHTS.read_bytes()).hexdigest():
        raise ValueError('Vessel weights changed')
    return rows, dict(unique_clips=len(seen), arm_qc=dict(qc), vessel_schema=SCHEMA, vessel_sha256=sha)


if __name__ == '__main__':
    import argparse
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('cache', type=Path)
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    rows, audit = baseline(args.source, args.cache, args.jobs)
    with (args.cache / 'historical.json').open('x') as output:
        json.dump([rows, audit], output, allow_nan=False)
    print(audit)
