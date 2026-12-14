"""Local v10 checks for same-visit stills. Individual percentages are not enabled."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import capture
import extension
import lower
import media
import predict as v9
import trial10


def load(directory=trial10.OUT):
    path = directory/'weights.json'
    model = json.loads(path.read_text())
    report = json.loads((directory/'study.json').read_text())
    if (model['schema'] != trial10.SCHEMA or report['schema'] != trial10.SCHEMA
            or report['field_validated'] is not False or model['field_validated'] is not False
            or model['research_only'] is not True or model['fields'] != list(extension.FIELDS)
            or model['penalty'] != extension.PENALTY or model['reference'] != 'Tanita MC-980 BIA'
            or report['weights_sha256'] != sha256(path.read_bytes()).hexdigest()
            or model['v9_sha256'] != sha256((v9.OUT/'region_weights.json').read_bytes()).hexdigest()):
        raise ValueError('Unexpected v10 study')
    for kind in ('full', 'crop'):
        fit = model['models'][kind]
        if (not extension.MIN_N <= fit['n'] <= 106 or np.shape(fit['coef']) != (4,)
                or not np.isfinite(fit['coef']).all() or set(fit['blocks'])-set(lower.REGIONS)):
            raise ValueError('Invalid fitted extension')
        for b in fit['blocks'].values():
            vals = np.array([b[k] for k in ('low', 'center', 'high', 'scale')], float)
            if (vals.shape != (4, 2) or not np.isfinite(vals).all() or np.min(vals) <= 0
                    or (np.diff(vals[:3], axis=0) < 0).any() or not extension.MIN_N <= b['n'] <= fit['n']):
                raise ValueError('Invalid extension support')
    return v9.load(), model['models']


def paired(rows, framing, models):
    """Unrounded internal endpoints for future blinded aggregate evaluation only."""
    old, fits = models
    result = v9.session(rows, framing, models=old, aggregate_evaluation=True)
    base = result['candidate']
    if base is None:
        return None, None, dict(reason=result['reason'], used_regions=[])
    anchors = [rows[j-1] for j in result['anchors']]
    pooled = extension.pool(anchors)
    bounds = old[0][2]['joint']['reference_range']
    value, used = extension.apply(fits[framing], pooled['x'], base, bounds)
    info = dict(anchors=result['anchors'], used_regions=used,
                available_counts=dict(zip(lower.REGIONS, pooled['counts'].tolist())),
                complete_lower_views=pooled['complete'],
                trained_regions=list(fits[framing]['blocks']))
    if not used:
        info['reason'] = 'no_supported_lower_region'
    return base, value, info


def analyze(paths, same_session=False, framing=None, detector=None):
    paths = list(map(Path, paths))
    if (not paths or any(p.suffix.lower() not in media.PHOTOS or not p.is_file() for p in paths)
            or (same_session and (framing not in ('crop', 'full') or len(paths) < 2))
            or (not same_session and framing is not None)):
        raise ValueError('Invalid stills or grouping declaration')
    detector = media.make_pose() if detector is None else detector
    out = dict(protocol=trial10.SCHEMA, field_validated=False, status='geometry_only', inputs=[])
    seen, rows = set(), []
    for i, path in enumerate(paths, 1):
        rgb = media.photo(path)
        keys = {(rgb.shape, sha256(x.tobytes()).digest()) for x in (rgb, rgb[:, ::-1])}
        if keys & seen:
            return dict(out, status='withheld', reason='duplicate_input')
        seen.update(keys)
        r = capture.measure(rgb, detector)
        if 'multiple_people' in r['reasons']:
            return dict(out, status='withheld', reason='multiple_people')
        rows.append(r)
        out['inputs'].append(dict(input=i, torso=r['contour'] is not None, torso_reasons=r['reasons'],
                                  visible_lower_regions=[k for k in lower.REGIONS if r['lower'][k] is not None]))
    if same_session:
        _, _, info = paired(rows, framing, load())
        out.update(framing=framing, session=info,
                   warning='One-visit research diagnostics only. Individual v10 estimates are not validated.')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('photos', nargs='+', type=Path)
    parser.add_argument('--same-session', action='store_true', help='Confirm distinct photos of one adult at one visit')
    parser.add_argument('--framing', choices=('full', 'crop'))
    args = parser.parse_intermixed_args()
    if args.same_session != bool(args.framing) or (args.same_session and len(args.photos) < 2):
        parser.error('For one session specify --same-session, --framing and at least two distinct images')
    cv2.setNumThreads(2)
    try:
        print(json.dumps(analyze(args.photos, args.same_session, args.framing), indent=2, allow_nan=False))
    except (ValueError, TypeError, IndexError, ArithmeticError, OSError, KeyError, RuntimeError,
            cv2.error, Image.DecompressionBombError):
        print(json.dumps(dict(status='withheld', reason='invalid_input_or_unavailable_model')))
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
