"""Rebuild the original v7 fold observations in an ignored local directory."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / 'rerun_studio'
CACHE = PRIVATE / 'studio.json'


def private_dir():
    if PRIVATE.is_symlink():
        raise ValueError('Expected a private local output directory')
    PRIVATE.mkdir(mode=0o700, exist_ok=True)
    PRIVATE.chmod(0o700)
    return PRIVATE


def write_private(name, text):
    """Replace only our own outputs. A shared reader never sees a partial cache."""
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=private_dir(), delete=False) as out:
        out.write(text)
    Path(out.name).replace(PRIVATE / name)


def save(source, jobs):
    sys.path.insert(0, str(ROOT / 'v7'))
    import collect

    rows, y = collect.dataset(source, jobs)
    if len(rows) != 106 or len(y) != 106 or sum(map(len, rows)) != 3476:
        raise ValueError('Unexpected cohort')
    data = dict(rows=rows, y=y.tolist())
    write_private(CACHE.name, json.dumps(
        data, allow_nan=False, default=lambda a: a.tolist()) + '\n')


def load():
    data = json.loads(CACHE.read_text())
    return data['rows'], np.asarray(data['y'], float)


if __name__ == '__main__':
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('--jobs', type=int, default=2)
    args = p.parse_args()
    save(args.source, args.jobs)
