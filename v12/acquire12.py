"""Collect measurements from the original matched recordings. Never save pixels."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'v10'), str(ROOT/'v11/walk')]
import capture
import anatomy
import profile_extract
import media


def screen(rgb, pose):
    # Reuse exactly one native pose/mask for all native-resolution measurements.
    detected = pose.infer(rgb)
    if pose.det.ambiguous:
        raise ValueError('Ambiguous subject')
    frozen = SimpleNamespace(infer=lambda _: detected, det=pose.det)
    kind, widths = profile_extract.measure(rgb, frozen)
    obs = capture.observe(rgb, frozen)
    check = anatomy.assess(obs)
    frame = {'view': kind}
    if widths is not None:
        frame['widths'] = widths.tolist()
    if check['accepted']:
        frame.update(torso=check['widths'], quality=check['quality'])
    return frame, obs


def record(item):
    pose = capture.field_study.detector()
    seen, frames, strong = set(), [], []
    for rgb in media.frames(item[1]):
        if rgb.shape != (540, 960, 3):
            raise ValueError('Unexpected recording resolution')
        current = {}
        strong.append(current)
        key = sha256(rgb).digest()
        if key in seen:
            frames.append(dict(view='duplicate'))
            continue
        seen.add(key)
        frame, native = screen(rgb, pose)
        frames.append(frame)
        # Match v10 exactly. Crops and full images remain in one person fold.
        for name, image in [('full', rgb), ('crop', rgb[84:404, 360:600])]:
            obs = native if name == 'full' else capture.observe(image, pose)
            if obs.get('error') == 'multiple_people':
                raise ValueError('Ambiguous recording')
            if 'error' in obs or obs['joints'][11, 0]-obs['joints'][12, 0] <= .265:
                break
            current[name] = capture.measure(image, pose, obs)
    return dict(frames=frames, strong=strong)


def validate(data):
    tally = Counter(f['view'] for r in data for f in r['frames'])
    prior = json.loads((ROOT/'v11/walk/results.json').read_text())['studio']['qc']
    if (len(data) != 106 or sum(tally.values()) != 3476 or
            any(len(r['frames']) != len(r['strong']) for r in data) or
            any(tally[k] != prior[k] for k in ('front','side'))):
        raise ValueError(f'Changed acquisition or coverage {tally}')
    return dict(tally)


def scalar(x):
    if isinstance(x, (np.ndarray, np.generic)):
        return x.tolist()
    raise TypeError(type(x).__name__)


def collect(source, jobs):
    if not 1 <= jobs <= 8:
        raise ValueError('Use 1 to 8 workers')
    data = capture.dataset(source, jobs, worker=record)
    print('View checks', validate(data), flush=True)
    return data


if __name__ == '__main__':
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('--jobs', type=int, default=3)
    p.add_argument('--private-cache', required=True, type=Path,
                   help='New file in an ignored rerun directory. Derived measurements are private.')
    a = p.parse_args()
    file = a.private_cache.resolve()
    if (not file.is_relative_to(ROOT) or not file.relative_to(ROOT).parts[0].startswith('rerun_')
            or len(file.relative_to(ROOT).parts)<2 or file.exists()):
        p.error('Select a fresh path under an ignored rerun_ directory')
    file.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    data = collect(a.source, a.jobs)
    text = json.dumps(data, default=scalar, allow_nan=False)
    with file.open('x') as out:
        out.write(text)
