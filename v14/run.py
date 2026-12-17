"""Check local same-visit 3D geometry or compare two guarded studio research fits."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import models, study
from v13 import run as media13, shape


def load(directory=study.OUT):
    raw = (directory/'weights.json').read_bytes()
    weights = json.loads(raw)
    evidence = json.loads((directory/'study.json').read_text())
    if (sha256(raw).hexdigest() != evidence['weights_sha256']
            or any(m['schema'] != models.SCHEMA or m['reference'] != study.earlier.REFERENCE
                   or m['research_only'] is not True or m['field_validated'] is not False
                   or m['penalty'] != .03 or m['adults'] != 106 for m in (weights, evidence))
            or not all(evidence[k+'_reproduced'] is True for k in ('records', 'v10', 'v13'))
            or weights['fields'] != list(models.FIELDS)
            or weights['levels'] != shape.LEVELS.tolist()
            or weights['columns'] != {k: list(v) for k, v in models.COLUMNS.items()}
            or set(weights['models']) != set(models.COLUMNS)):
        raise ValueError('Unverified model')
    for name, m in weights['models'].items():
        models.validate(m, name)
    return weights['models']


def read_record(path):
    def unique(pairs):
        if len(pairs) != len(dict(pairs)):
            raise ValueError('Repeated fields')
        return dict(pairs)
    raw = json.loads(Path(path).read_text(), object_pairs_hook=unique)
    if (not isinstance(raw, dict) or set(raw) != set(models.FIELDS)
            or any(type(v) not in (int, float) for v in raw.values())):
        raise ValueError('Supply only the four numeric fields')
    return models.design([[raw[k] for k in models.FIELDS]])


def estimate(fits, records, diameters):
    designs = dict(records=records, v14=np.c_[records, shape.features(diameters)[None, :]])
    out = {}
    for name, x in designs.items():
        p, allowed = models.predict(fits[name], x)
        if allowed[0]:
            out[name+'_pct'] = round(float(p[0]), 2)
        else:
            out[name+'_withheld'] = 'input_or_prediction_outside_training_range'
    return out


def analyze(paths, *, same_session, studio=False, research=False, record=None, detector=None):
    if (not same_session or (research and not studio) or research != (record is not None)):
        raise ValueError('Confirm one visit and provide records only for studio research')
    records = read_record(record) if research else None
    pose = media13.media.make_pose() if detector is None else detector
    views, seen, counts = [], set(), Counter()
    out = dict(schema=models.SCHEMA, field_validated=False, status='withheld')
    paths = list(map(Path, paths))
    for rgb in media13.inputs(paths):
        if studio and rgb.shape != (540, 960, 3):
            return dict(out, reason='different_studio_framing')
        if media13.seen_before(seen, rgb):
            if len(paths) > 1:
                return dict(out, reason='duplicate_or_reflection')
            counts['duplicate'] += 1
            continue
        frame, _ = media13.inspect(rgb, pose)
        view = shape.view(frame)
        if view is None:
            counts['unsupported_pose_or_edges'] += 1
        else:
            counts[view.bin] += 1
            views.append(view)
    d = shape.reconstruct(views)
    out.update(frames=dict(counts), reconstructed=d is not None)
    if d is None:
        return dict(out, reason='insufficient_geometry')
    if not research:
        return dict(out, status='geometry_only')
    out.update(estimate(load(), records, d), target=study.earlier.REFERENCE)
    if 'v14_pct' in out or 'records_pct' in out:
        out['status'] = 'research'
    return out


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('paths', nargs='+', type=Path, help='One turn or at least three distinct full frames')
    p.add_argument('--same-session', required=True, action='store_true',
                   help='Confirm all inputs belong to one adult at one visit')
    p.add_argument('--studio', action='store_true', help='Confirm original studio capture protocol')
    p.add_argument('--research', action='store_true', help='Run experimental BIA comparison')
    p.add_argument('--record', type=Path, help='Private JSON with age, female (0/1), height_cm, weight_kg')
    a = p.parse_args()
    if (a.research and not a.studio) or a.research != (a.record is not None):
        p.error('A research comparison requires --studio --research --record together')
    cv2.setNumThreads(1)
    try:
        print(json.dumps(analyze(**vars(a)), indent=2, allow_nan=False))
    except (cv2.error, Image.DecompressionBombError, ArithmeticError, ValueError, TypeError,
            KeyError, IndexError, RuntimeError, OSError, np.linalg.LinAlgError):
        print(json.dumps(dict(status='withheld', reason='invalid_media_record_or_model')))
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
