"""Rebuild the private BodyM indices from an existing local copy. No network access."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from v7.silhouette import SPLITS


def index(root, split):
    total, _, expected = SPLITS[split]
    base = root / split
    files = [base / name for name in
             ('measurements.csv', 'hwg_metadata.csv', 'subject_to_photo_map.csv')]
    for name in ('mask', 'mask_left'):
        files.extend((base / name).glob('*.png'))
    if len(files) != 2 * total + 3:
        raise ValueError('Missing masks or unexpected file count')
    values = {}
    for path in files:
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError('Invalid index path')
        buf = path.read_bytes()
        # MD5 matches the object tags in the publisher listing. SHA-256 pins the whole index.
        values[path.relative_to(root).as_posix()] = [len(buf), hashlib.md5(buf).hexdigest()]
    payload = json.dumps(values, sort_keys=True).encode('utf-8')
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError('Input bytes differ from the studied dataset version')
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='Private directory containing train, testA and testB')
    parser.add_argument('--check', action='store_true', help='Verify inputs without writing any files')
    args = parser.parse_args()
    os.umask(0o077)
    for split in SPLITS:
        payload = index(args.root, split)
        out = args.root / (split + '_index.json')
        if out.is_symlink():
            raise ValueError('Unexpected link')
        if out.exists():
            if out.read_bytes() != payload:
                raise ValueError('Existing index differs')
        elif not args.check:
            with out.open('xb') as handle:
                handle.write(payload)
        print(split, 'verified')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError):
        raise SystemExit('Check the local BodyM split files and pinned index version.')
