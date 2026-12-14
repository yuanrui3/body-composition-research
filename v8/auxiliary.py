"""Count local torso bands worth testing as auxiliary inputs. No model or score."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

import views  # Resolve the same local geometry modules as v8 inference.
import anatomy
import field
import geometry
import media
import portrait


# Retain frontal pose, torso and arm visibility. Recheck boundaries locally.
LOCAL = {'raised_arm', 'arm_crossing', 'arms_asymmetric',
         'unresolved_boundary', 'unstable_outline'}
BANDS = np.split(np.arange(len(anatomy.ROWS)), 6)


def _local(obs):
    """Exclude joined seams and rows close to a projected arm, on both sides."""
    k = obs['joints']
    span = k[11, 0] - k[12, 0]
    _, left, right, valid, joined, _, cut = anatomy.segment(obs)
    keep = valid & ~joined & ~cut
    for side, sign, edge in [(0, 1, right), (1, -1, left)]:
        arm = k[[11+side, 13+side, 15+side], :2]
        path = np.vstack([np.linspace(a, b, 100) for a, b in zip(arm, arm[1:])])
        # Exploratory clearance in torso lengths, beyond the measured edge.
        near = abs(path[:, 1] - anatomy.ROWS[:, None]/media.UNIT) < .06
        inside = sign*path[:, 0] < edge[:, None]/media.UNIT + .08
        keep &= ~(near & inside).any(1)
    result = np.full(len(BANDS), np.nan)
    for j, band in enumerate(BANDS):
        ix = band[keep[band]]
        if len(ix) < 7:
            continue
        width = (left+right)[ix]
        if np.median(abs(left[ix]-right[ix])/width) <= .205:
            result[j] = np.median(width)/(span*media.UNIT)
    return result


def _repeatable(widths):
    """Filter each band across scales. Only counts and band indices leave this screen."""
    bands = []
    for j, col in enumerate(widths.T, 1):
        good = col[np.isfinite(col)]
        if (len(good) >= field.MIN_PASSES and good.min() >= .44 and good.max() <= 1.42
                and np.max(abs(good-np.median(good))) <= .075):
            bands.append(j)
    return bands


def _inspect(image, detector):
    obs = [media.observe(v, detector) for v in field.sizes(image)]
    checks = [portrait.assess(o) for o in obs]
    row = geometry.features(obs, checks)
    widths = np.full((len(obs), len(BANDS)), np.nan)
    if 'multiple_people' not in row['reasons']:
        for i, (o, check) in enumerate(zip(obs, checks)):
            if not (set(check['reasons']) - LOCAL):
                widths[i] = _local(o)
    bands = _repeatable(widths)
    status = dict(tested_scales=len(obs), portrait_passes=row['passed_sizes'],
                  reasons=row['reasons'], band_passes=np.isfinite(widths).sum(0).tolist(),
                  repeatable_bands=bands, count=len(bands))
    return status, widths


def inspect(image, detector):
    return _inspect(image, detector)[0]


def audit(image, detector, stress=False):
    result, widths = _inspect(image, detector)
    if stress:
        small = cv2.resize(image, None, fx=.97, fy=.97, interpolation=cv2.INTER_AREA)
        tests = [('resized', small), ('mirrored', image[:, ::-1]),
                 ('mirrored_resized', small[:, ::-1])]
        probes = {name: _inspect(v, detector) for name, v in tests}
        bands = set(result['repeatable_bands'])
        for probe, _ in probes.values():
            bands.intersection_update(probe['repeatable_bands'])
        # Each transform must qualify independently. Require agreement on all
        # available widths, too. A transformed image is never an extra view.
        combined = np.vstack([widths]+[w for _, w in probes.values()])
        result.update(stress={k: v['repeatable_bands'] for k, (v, _) in probes.items()},
                      common_bands=sorted(bands),
                      stable_bands=sorted(bands.intersection(_repeatable(combined))))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('images', nargs='+', type=Path)
    parser.add_argument('--stress', action='store_true',
                        help='Repeat at 97%% size, mirrored, and mirrored at 97%% size')
    args = parser.parse_args(argv)
    cv2.setNumThreads(2)
    try:
        detector = media.make_pose()
        inputs = []
        for i, path in enumerate(args.images, 1):
            if not path.is_file() or path.suffix.lower() not in media.PHOTOS:
                raise ValueError('Expected a local still')
            inputs.append(dict(input=i, **audit(media.photo(path), detector, args.stress)))
        print(json.dumps(dict(status='diagnostics_only', inputs=inputs), allow_nan=False))
    except (ValueError, OSError, RuntimeError, cv2.error, Image.DecompressionBombError):
        print(json.dumps(dict(status='withheld', reasons=['invalid_local_input_or_detector'])))
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
