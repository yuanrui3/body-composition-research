"""Four-setup MetabolicMosaic screen and paired-DXA evaluation, intended for the data holder."""
import argparse
import csv
import json
from pathlib import Path

import cv2
from PIL import Image

if __package__:
    from . import change
else:
    import change

PANEL = [(h, p) for h in ('floor', 'table') for p in ('a', 'relaxed')]
K = 2


def screen(images, *, confirmed=False):
    """Count paired availability without opening DXA files or outputting individual scores."""
    if not confirmed:
        raise change.Invalid('Confirm independent adult visits and permission before screening.')
    visits, meta, panel, people = change.selection(Path(images), K)
    if panel != PANEL:
        raise change.Invalid('Use the four fixed floor/table and a/relaxed frontal setups.')
    result = change.decode(visits, meta, panel, K, change.frozen_scorer())
    result.update(stage='image_screen_only', dxa_read=False, coverage={})
    for split in change.SPLITS:
        keys = [p for p in people if meta[p][0] == split]
        eligible = 0
        missing = 0
        counts = {'_'.join(k): 0 for k in panel}
        for p in keys:
            pair = [visits[v] for v in people[p]]
            supported = [all(v['scores'][i] is not None for v in pair) for i in range(len(panel))]
            for index, flag in enumerate(supported):
                counts['_'.join(panel[index])] += int(flag)
            eligible += int(all(supported))
            missing += int(any(v['photos'].get(s) is None for v in pair for s in panel))
        result['coverage'][split] = dict(offered=len(keys), missing=missing, retained=eligible,
                                        unsupported=len(keys)-eligible-missing, supported_by_setup=counts)
    result['meets_image_counts'] = (result['coverage']['development']['retained'] > 0 and
                                     result['coverage']['test']['retained'] >= change.fusion.MIN_N)
    return result


def evaluate(images, references, digest, *, confirmed=False):
    if not confirmed:
        raise change.Invalid('Confirm independent adult visits, same-day DXA and permission.')
    if change.selection(Path(images), K)[2] != PANEL:
        raise change.Invalid('Expected all four frontal setups.')
    return change.evaluate(images, K, confirmed=True, references=references, expected=digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('images', type=Path)
    parser.add_argument('--confirm-paired', action='store_true')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--screen', action='store_true')
    mode.add_argument('--references', type=Path)
    parser.add_argument('--expect-sha256')
    args = parser.parse_args()
    if bool(args.references) != bool(args.expect_sha256):
        parser.error('Supply the screen digest with the reference file only.')
    cv2.setNumThreads(1)
    try:
        result = (screen(args.images, confirmed=args.confirm_paired) if args.screen else
                  evaluate(args.images, args.references, args.expect_sha256, confirmed=args.confirm_paired))
        print(json.dumps(result, indent=2, allow_nan=False))
    except change.Invalid as exc:
        parser.exit(2, str(exc)+'\n')
    except (OSError, RuntimeError, TypeError, ValueError, KeyError, ImportError, AttributeError,
            ArithmeticError, csv.Error, cv2.error, Image.DecompressionBombError):
        parser.exit(2, 'Check the local model, manifests and images. No evaluation was saved.\n')


if __name__ == '__main__':
    main()
