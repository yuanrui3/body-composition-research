"""Compare frozen v8 and v9 on private, independently measured adult visits.

Optional selection check before reviewing reference values
    python -B v9/external.py images.csv --freeze
Evaluation
    python -B v9/external.py images.csv references.csv --confirm-paired

images.csv has one row per preselected still
    person_id,visit_id,photo_date,framing,image
    p01,v1,2025-06-10,crop,photos/a.png
    p01,v1,2025-06-10,crop,photos/b.png

references.csv has one verified measurement per visit
    person_id,visit_id,test_date,method,device,reference_pct,adult,permitted,matched
    p01,v1,2025-06-10,BIA,device_a,24.7,yes,yes,yes

Use local relative image paths and pseudonymous IDs. See external.md for
eligibility, reference methods, paired metrics and the small-sample rule.
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import date
from functools import partial
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image

import regions
import media
import fusion


IMAGES = 'person_id,visit_id,photo_date,framing,image'
REFERENCES = 'person_id,visit_id,test_date,method,device,reference_pct,adult,permitted,matched'
METHODS = {'BIA', 'DXA', 'HYDROSTATIC', 'BOD_POD', 'CONSUMER_SCALE'}


class Invalid(ValueError):
    """Only static, non-identifying messages may be passed to the command line."""


def _table(path, fields):
    if path.is_symlink() or not path.is_file():
        raise Invalid('Expected a local CSV file.')
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != fields.split(','):
            raise Invalid('Expected header ' + fields)
        for cells in reader:
            if len(cells) != len(fields.split(',')) or not all(c.strip() for c in cells):
                raise Invalid('Each row must include all fields exactly once.')
            person, visit, day, *rest = (c.strip() for c in cells)
            if any(not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', k)
                   for k in (person, visit)):
                raise Invalid('Use simple pseudonymous person and visit codes.')
            try:
                if date.fromisoformat(day).isoformat() != day:
                    raise ValueError
            except ValueError:
                raise Invalid('Supply exact dates as YYYY-MM-DD.') from None
            yield (person.lower(), visit.lower()), day, rest


def _selection(path):
    visits, files = {}, set()
    root = path.resolve().parent
    for key, day, (framing, name) in _table(path, IMAGES):
        if framing not in ('crop', 'full'):
            raise Invalid('Expected crop or full.')
        visit = visits.setdefault(key, dict(day=day, framing=framing, paths=[]))
        if (day, framing) != (visit['day'], visit['framing']):
            raise Invalid('Each visit must have one date and framing.')
        rel = Path(name)
        if rel.is_absolute() or '..' in rel.parts or ':' in name or '\\' in name:
            raise Invalid('Use local relative paths only.')
        image = (root/rel).resolve(strict=True)
        if not image.is_relative_to(root) or not image.is_file() or image.suffix.lower() not in media.PHOTOS:
            raise Invalid('Expected a local still within the manifest directory.')
        stat = image.stat()
        inode = (stat.st_dev, stat.st_ino)
        if inode in files:
            raise Invalid('Repeated file.')
        files.add(inode)
        visit['paths'].append(image)
    if not visits:
        raise Invalid('Empty image selection.')
    return visits


def _references(path, visits):
    labels = {}
    for key, day, (method, device, value, adult, permitted, matched) in _table(path, REFERENCES):
        if key in labels or key not in visits or visits[key]['day'] != day:
            raise Invalid('Require one matching test per person, visit and capture date.')
        if (adult, permitted, matched) != ('yes', 'yes', 'yes'):
            raise Invalid('Verify adulthood, permission and same-visit matching first.')
        if method not in METHODS or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,47}', device):
            raise Invalid('Expected a supported method and a simple instrument code.')
        if not re.fullmatch(r'[0-9]+(?:\.[0-9]+)?', value) or not 0 < float(value) < 100:
            raise Invalid('Expected a measured percentage strictly between 0 and 100.')
        labels[key] = (method, device.lower(), float(value))
    if labels.keys() != visits.keys():
        raise Invalid('Include every visit, even if no photos are expected to pass.')
    return labels


def _decode(visits, detector=None):
    """Never pass a label or identifier to the image estimator."""
    digest, seen = sha256(), set()
    for key, visit in visits.items():
        digest.update(json.dumps([*key, visit['day'], visit['framing']]).encode())
        rows = []
        for path in visit['paths']:
            rgb = media.photo(path)
            original, mirrored = (sha256(a.tobytes()).digest() for a in (rgb, rgb[:, ::-1]))
            content = (rgb.shape, min(original, mirrored))
            if content in seen:
                raise Invalid('Repeated or reflected decoded still.')
            seen.add(content)
            digest.update(json.dumps(rgb.shape).encode() + original)
            if detector is not None:
                rows.append(regions.measure(rgb, detector))
        visit['rows'] = rows
    return digest.hexdigest()


def freeze(images):
    visits = _selection(Path(images))
    return dict(selection_sha256=_decode(visits), visits=len(visits),
                people=len({p for p, _ in visits}), images=sum(len(v['paths']) for v in visits.values()))


def _scorer():
    from predict import load, session
    return partial(session, models=load(), aggregate_evaluation=True)


def _scores(visit, score):
    rows = visit['rows']
    if len(rows) < 2:
        return None, None, 0, 'singleton'
    if any('multiple_people' in row['reasons'] for row in rows):
        return None, None, 0, 'ambiguous'
    result = score(rows, visit['framing'])
    b, c, added = result['baseline'], result['candidate'], result['added_views']
    for p in (b, c):
        if p is not None and (isinstance(p, bool) or not math.isfinite(p) or not 0 < p < 100):
            raise Invalid('Invalid model output.')
    if type(added) is not int or not 0 <= added <= len(rows):
        raise Invalid('Invalid auxiliary view count.')
    if b is None:
        status = 'neither' if c is None else 'candidate_only'
    else:
        status = 'baseline_only' if c is None else 'paired'
    if result.get('reason') == 'insufficient_validation' and c is None:
        status = 'candidate_validation_withheld'
    return b, c, added, status


def _errors(records, keys):
    """Average errors within each adult before comparing or resampling adults."""
    grouped = defaultdict(list)
    for person, target, predictions in records:
        if all(predictions[k] is not None for k in keys):
            grouped[person].append([predictions[k]-target for k in keys])
    summary = dict(people=len(grouped), visits=sum(map(len, grouped.values())))
    if len(grouped) < fusion.MIN_N:
        return dict(summary, status='coverage_only')
    absolute = np.array([np.abs(grouped[p]).mean(axis=0) for p in sorted(grouped)])
    signed = np.array([np.mean(grouped[p], axis=0) for p in sorted(grouped)])
    for j, name in enumerate(keys):
        summary[name] = dict(mae=float(absolute[:, j].mean()), bias=float(signed[:, j].mean()))
    if len(keys) == 2:
        change = absolute[:, 1]-absolute[:, 0]
        summary['candidate_minus_baseline_mae'] = dict(
            **fusion.interval(change), better=int((change < -1e-9).sum()),
            worse=int((change > 1e-9).sum()))
    return summary


def evaluate(images, references, *, confirmed=False, expected=None):
    if confirmed is not True:
        raise Invalid('Confirm independent, preselected, label-free inputs and verified measurements.')
    visits = _selection(Path(images))
    labels = _references(Path(references), visits)
    digest = _decode(visits, media.make_pose())
    if expected is not None and digest != expected:
        raise Invalid('Image selection changed after the freeze.')
    score = _scorer()
    groups, counts = defaultdict(list), defaultdict(Counter)
    for key, visit in visits.items():
        method, device, y = labels[key]
        stratum = method, device, visit['framing']
        b, c, added, status = _scores(visit, score)
        groups[stratum].append((key[0], y, dict(baseline=b, candidate=c, added=added)))
        counts[stratum].update([status])
        counts[stratum].update(images=len(visit['paths']), visits_with_auxiliary=int(added>0))
    strata = []
    for (method, device, framing), records in sorted(groups.items()):
        supplemented = [r for r in records if r[2]['added'] > 0]
        strata.append(dict(method=method, device=device, framing=framing, visits=len(records),
                           people=len({r[0] for r in records}),
                           counts=dict(counts[method, device, framing]),
                           baseline_support=_errors(records, ['baseline']),
                           candidate_support=_errors(records, ['candidate']),
                           paired=_errors(records, ['baseline','candidate']),
                           paired_supplemented=_errors(supplemented, ['baseline','candidate'])))
    return dict(selection_sha256=digest, checked_against_freeze=expected is not None,
                visits=len(visits), people=len({p for p, _ in visits}),
                units='percentage points, bias = prediction minus reference',
                minimum_people=fusion.MIN_N, strata=strata,
                warning='Small groups report coverage only. Selected samples cannot establish '
                        'accuracy for an individual or the wider population.')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument('images', type=Path)
    p.add_argument('references', type=Path, nargs='?')
    p.add_argument('--freeze', action='store_true', help='Check and hash the preselected images without labels.')
    p.add_argument('--expect-sha256', help='Require the selection digest from the freeze step.')
    p.add_argument('--confirm-paired', action='store_true',
                   help='I verified eligible independent adults, permitted use, fixed label-free views '
                        'and a measured same-visit reference for every visit.')
    args = p.parse_args(argv)
    if args.freeze and (args.references or args.confirm_paired or args.expect_sha256):
        p.error('--freeze accepts only the image manifest.')
    if not args.freeze and not args.references:
        p.error('Provide references.csv or use --freeze.')
    cv2.setNumThreads(1)
    try:
        result = (freeze(args.images) if args.freeze else
                  evaluate(args.images, args.references, confirmed=args.confirm_paired,
                           expected=args.expect_sha256))
        print(json.dumps(result, indent=2, allow_nan=False))
    except Invalid as e:
        print(json.dumps(dict(status='withheld', reason=str(e))))
        return 2
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError, ImportError, ArithmeticError, csv.Error,
            cv2.error, Image.DecompressionBombError):
        print(json.dumps(dict(status='withheld', reason='Check local inputs, model files and detector.')))
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
