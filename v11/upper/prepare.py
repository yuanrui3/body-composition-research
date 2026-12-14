"""Select two frames per recording, without looking at body-fat labels."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'v6'))
sys.path.insert(0, str(ROOT/'v7'))
import field_study
from extract import extract


def prepare(source, private, jobs):
    private.mkdir(mode=0o700, parents=True, exist_ok=False)
    with TemporaryDirectory() as folder:
        cache = Path(folder)
        extract(source/'Movement_NoFace.rar', cache/'movies')
        items = sorted(field_study.matched(source, cache),
                       key=lambda row: sha256(('paired3/'+row[0]).encode()).digest())
        outputs = [(key, path, private/f'{i:03}') for i, (key, path, _) in enumerate(items)]
        field_study.prepare(outputs, jobs)


if __name__ == '__main__':
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('private', type=Path)
    p.add_argument('--jobs', type=int, default=3)
    args = p.parse_args()
    prepare(args.source, args.private, args.jobs)
