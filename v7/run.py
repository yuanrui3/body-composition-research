"""Local v7 portrait experiment. Single-adult stills only. No automatic grouping."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

import geometry
import hybrid
import partial
import field
import media
import portrait


def inspect(rgb, pose):
    images = list(field.sizes(rgb))
    observations = [media.observe(im, pose) for im in images]
    checks = [portrait.assess(o) for o in observations]
    row = geometry.features(observations, checks)
    row.update(recovered=False, retry=None)
    if row['portrait'] is None:
        extra = partial.combine(images, checks, pose)
        row.update(recovered=extra['accepted'], retry=extra['retry'])
        if extra['accepted']:
            row['passed_sizes'] = extra['passed_sizes']
        if 'multiple_people' in extra['reasons']:
            row['reasons'] = ['multiple_people']
    return row


def scores(row, models):
    """Withhold the hybrid value unless both fits support the exact same photo."""
    status = dict(status='withheld', reasons=row['reasons'], passed_sizes=row['passed_sizes'],
                  recovered=row['recovered'], retry=row['retry'])
    if models is None:
        if row['portrait'] is not None or row['recovered']:
            status['status'] = 'quality_check_only'
        return status, None
    status.update(v6_pct=None, v7_pct=None)
    if row['portrait'] is None or row['recovered'] or 'multiple_people' in row['reasons']:
        return status, None
    old, model, encoder = models
    x = np.array(row['portrait'])
    v6, reason = portrait.supported_score(old, x)
    if reason:
        return dict(status, reasons=[reason]), None
    status['v6_pct'] = round(v6, 2)
    if row['contour'] is None:
        return status, None
    contour = np.array(row['contour'])
    if np.any(contour < model['contour_low']) or np.any(contour > model['contour_high']):
        return dict(status, reasons=['outside_training_range']), None
    v7, reason = portrait.supported_score(model, hybrid.design(x, contour, encoder))
    if reason:
        return dict(status, reasons=[reason]), None
    status.update(status='research_only', reasons=[], v7_pct=round(v7, 2))
    return status, (v6, v7)


def session(rows, pairs):
    for reason in ('duplicate_input', 'multiple_people'):
        if any(reason in row['reasons'] for row in rows):
            return dict(status='withheld', reasons=[reason])
    selected = [i for i, pair in enumerate(pairs) if pair is not None]
    if len(selected) < 2:
        return dict(status='withheld', reasons=['need_two_supported_portraits'])
    a = np.array([pairs[i] for i in selected])
    mean, spread = a.mean(0), np.ptp(a, axis=0)
    return dict(status='research_only', reasons=[], used_inputs=[i+1 for i in selected],
                v6_pct=round(float(mean[0]), 2), v7_pct=round(float(mean[1]), 2),
                v6_spread_pp=round(float(spread[0]), 3), v7_spread_pp=round(float(spread[1]), 3))


def analyze(paths, *, research=False, same_session=False, pose=None):
    paths = list(map(Path, paths))
    if len(paths) < (2 if same_session else 1) or any(
            not p.is_file() or p.suffix.lower() not in media.PHOTOS for p in paths):
        raise ValueError('Expected local stills')
    result = dict(protocol='v7_hybrid', field_validated=False, inputs=[])
    models = None
    if research is True:
        try:
            models = portrait.load(portrait.WEIGHTS), *hybrid.load()
        except (OSError, ValueError, TypeError, KeyError, ArithmeticError):
            return dict(result, status='withheld', reasons=['model_not_supported'])
        result.update(reference_method=models[1]['reference_method'],
                      warning='Experimental studio estimates. No field validation. '
                              'A narrow spread cannot establish accuracy.')
    if pose is None:
        pose = media.make_pose()
    seen, pairs = set(), []
    for index, path in enumerate(paths, 1):
        image = media.photo(path)
        key = image.shape, sha256(np.ascontiguousarray(image)).digest()
        if key in seen:
            out = dict(status='withheld', reasons=['duplicate_input'], passed_sizes=0, recovered=False)
            pair = None
        else:
            seen.add(key)
            out, pair = scores(inspect(image, pose), models)
        result['inputs'].append(dict(input=index, **out))
        pairs.append(pair)
    if same_session and research is True:
        result['session'] = session(result['inputs'], pairs)
    if models is None:
        result['status'] = 'quality_check_only'
    else:
        result['status'] = 'research_only' if any(p is not None for p in pairs) else 'withheld'
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('photos', type=Path, nargs='+')
    parser.add_argument('--research', action='store_true', help='Request exploratory BIA scores')
    parser.add_argument('--same-session', action='store_true',
                        help='Compare same-visit means of the same supported portraits of one adult')
    args = parser.parse_intermixed_args(argv)
    if args.same_session and (len(args.photos) < 2 or not args.research):
        parser.error('--same-session requires at least two photos and --research')
    cv2.setNumThreads(2)
    try:
        out = analyze(args.photos, research=args.research, same_session=args.same_session)
        print(json.dumps(out, indent=2, allow_nan=False))
        return 2 if out.get('reasons') == ['model_not_supported'] else 0
    except (ValueError, OSError, RuntimeError, cv2.error, Image.DecompressionBombError):
        print(json.dumps(dict(status='withheld', reasons=['invalid_local_input_or_detector'])))
        return 2


if __name__ == '__main__':
    sys.exit(main())
