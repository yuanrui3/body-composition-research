"""Private evaluation of frozen v6 changes against two independent DXA visits."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from importlib.util import find_spec
from itertools import combinations
import json
from math import comb
from pathlib import Path
import re
import sys

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'v9'))
import external
import fusion
import media
import portrait

Invalid = external.Invalid
SCHEMA = 'v10-matched-change-1'
IMAGES = 'person_id,visit_id,photo_date,split,recorded_sex,height_code,pose_code,image'
WEIGHTS = '28883d199ebd4f46d7c807eb8667cee4741cf8a2ba805b82be1468e835035018'
DETECTOR = '77424b41ab8a8bfbe624e659270410484a88b65d3306e41dc2a340c7a508fafc'
LANDMARK = 'e9a5c5cb17f736fafd4c2ec1da3b3d331d6edbe8a0d32395855aeb2cdfd64b9f'
SPLITS = ('development', 'test')
GROUPS = ('female', 'male', 'unknown')
ARMS = ('matched', 'unmatched', 'best_single', 'no_change')


def frozen_scorer():
    """The v6 calibration study used unrounded scores from the portrait route."""
    landmark = Path(find_spec('mediapipe').origin).parent/'modules/pose_landmark/pose_landmark_full.tflite'
    for path, expected in [(portrait.WEIGHTS, WEIGHTS), (ROOT/'v6/detector.onnx', DETECTOR),
                           (landmark, LANDMARK)]:
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise Invalid('Unexpected v6 model version.')
    detector = media.make_pose()
    model = portrait.load(portrait.WEIGHTS)

    def score(rgb):
        view = portrait.measure(rgb, detector)
        if 'multiple_people' in view['reasons']:
            return None
        x = portrait.design(view)
        if x is None:
            return None
        value, issue = portrait.supported_score(model, x)
        if issue is not None:
            return None
        if not np.isfinite(value) or not 0 < value < 100:
            raise Invalid('Invalid v6 prediction.')
        return float(value)
    return score


def selection(images, k):
    """Read exactly two dated visits. A dash explicitly records an absent image."""
    root = images.resolve().parent
    visits, meta, panel = {}, {}, set()
    by_person = defaultdict(list)
    for key, day, fields in external._table(images, IMAGES):
        person = key[0]
        split, sex, height, pose, name = fields
        if split not in SPLITS or sex not in GROUPS or meta.setdefault(person, (split, sex)) != (split, sex):
            raise Invalid('Expected one fixed split and recorded sex per person. Use unknown if missing.')
        if any(not re.fullmatch('[a-z0-9][a-z0-9_-]{0,31}', v) for v in (height, pose)):
            raise Invalid('Use lowercase protocol codes for height and pose.')
        setup = height, pose
        panel.add(setup)
        if key not in visits:
            by_person[person].append(key)
            visits[key] = dict(day=day, photos={})
        visit = visits[key]
        if day != visit['day'] or setup in visit['photos']:
            raise Invalid('Require one date per visit and one preselected photo per setup.')
        path = None
        if name != '-':
            if Path(name).is_absolute() or '..' in Path(name).parts or ':' in name or '\\' in name:
                raise Invalid('Local relative stills only.')
            path = (root/name).resolve(strict=True)
            if not path.is_relative_to(root) or not path.is_file() or path.suffix.lower() not in media.PHOTOS:
                raise Invalid('Local relative stills only.')
        visit['photos'][setup] = path
    if {split for split, sex in meta.values()} != set(SPLITS):
        raise Invalid('Need separate development and test adults.')
    for keys in by_person.values():
        keys.sort(key=lambda key: visits[key]['day'])
        if len(keys) != 2 or visits[keys[0]]['day'] == visits[keys[1]]['day']:
            raise Invalid('Require two distinct dated visits per person.')
    if not 2 <= k < len(panel):
        raise Invalid('Need at least two photos per visit and more distinct setups than the budget.')
    if comb(len(panel), k) > 100000:
        raise Invalid('Preselect a smaller setup panel for exhaustive comparison.')
    return visits, meta, sorted(panel), by_person


def decode(visits, meta, panel, k, score=None):
    digest = sha256(json.dumps([SCHEMA, WEIGHTS, DETECTOR, LANDMARK, k, panel]).encode())
    seen = set()
    for key, visit in sorted(visits.items()):
        digest.update(json.dumps([*key, visit['day'], *meta[key[0]]]).encode())
        visit['scores'] = []
        for setup in panel:
            path = visit['photos'].get(setup)
            if path is None:
                digest.update(b'-')
                visit['scores'].append(None)
                continue
            rgb = media.photo(path)
            left, right = (sha256(x.tobytes()).digest() for x in (rgb, rgb[:, ::-1]))
            identity = (rgb.shape, min(left, right))
            if identity in seen:
                raise Invalid('Repeated or reflected photo within or across visits or splits.')
            seen.add(identity)
            digest.update(json.dumps(rgb.shape).encode()+left)
            if score is not None:
                visit['scores'].append(score(rgb))
    return dict(protocol=SCHEMA, selection_sha256=digest.hexdigest(), distinct_photos=len(seen),
                setups=len(panel), photos_per_visit=k, eligible_population=len(meta))


def change_loss(before, after, target):
    """Signed shifts here are vectors over equal-sized subsets. Exclude same-set pairs.

    Sum absolute error across every distinct ordered pair in O(n log n), without
    allocating a matrix of all n*n differences. The diagonal is the matched arm.
    """
    n = len(before)
    if before.shape != (n,) or after.shape != (n,) or n < 2:
        raise Invalid('Need at least two comparable subsets.')
    adjusted = after-target
    diagonal = np.abs(adjusted-before).sum()
    ordered = np.sort(before)
    prefix = np.r_[0., np.cumsum(ordered)]
    left = np.searchsorted(ordered, adjusted)
    all_pairs = (adjusted*(2*left-n)+prefix[-1]-2*prefix[left]).sum()
    return float(diagonal/n), max(0., float((all_pairs-diagonal)/(n*(n-1))))


def development_choice(values, target):
    """No test values or test outcomes are supplied here."""
    return int(np.argmin(np.abs(values[:, 1]-values[:, 0]-target[:, None]).mean(0)))


def losses(values, target, best, k):
    """Average absolute errors before reducing across adults. Keep both visit marginals fixed."""
    n, visits, setups = values.shape
    if (visits != 2 or target.shape != (n,) or not 0 <= best < setups or not 2 <= k < setups
            or not np.isfinite(values).all() or not np.isfinite(target).all()):
        raise Invalid('Invalid study dimensions or values.')
    groups = np.array(list(combinations(range(setups), k)))
    out = []
    for visits, change in zip(values, target, strict=True):
        before, after = visits[:, groups].mean(axis=2)
        matched, unmatched = change_loss(before, after, change)
        single = abs(visits[1, best]-visits[0, best]-change)
        out.append([matched, unmatched, single, abs(change)])
    return np.asarray(out)


def summary(errors, offered):
    n = len(errors)
    report = dict(offered=int(offered), compared=n, status='coverage_only')
    if n < fusion.MIN_N:
        return report
    mae = {k: float(v) for k, v in zip(ARMS, errors.mean(0), strict=True)}
    paired = {}
    for j, arm in enumerate(ARMS[1:], 1):
        delta = errors[:, 0]-errors[:, j]
        paired[arm] = dict(**fusion.interval(delta), helped=int((delta < -1e-9).sum()),
                           hurt=int((delta > 1e-9).sum()), tied=int((np.abs(delta) <= 1e-9).sum()))
    baseline = ('best_single', 'no_change')
    beats = all(paired[k]['mean'] < -1e-9 for k in baseline)
    clear = all(paired[k]['ci95'][1] < 0 for k in baseline)
    decision = ('drop_multi_photo_claim' if not beats else
                'lower_mae_uncertain' if not clear else 'lower_mae_for_both_in_this_sample')
    report.update(status='evaluated', mae=mae, matched_minus=paired,
                  beats_both_simple_baselines=beats, decision=decision)
    return report


def evaluate(images, k, *, confirmed=False, references=None, expected=None):
    if confirmed is not True:
        raise Invalid('Verify independent adults, permissions, label-free views and paired visits.')
    visits, meta, panel, people = selection(Path(images), k)
    score = None if references is None else frozen_scorer()
    report = decode(visits, meta, panel, k, score)
    if references is None:
        return report
    if report['selection_sha256'] != expected:
        raise Invalid('Require the matching pre-outcome photo selection digest.')
    refs = external._references(Path(references), visits)
    if {method for method, device, y in refs.values()} != {'DXA'} or len(
            {device for method, device, y in refs.values()}) != 1:
        raise Invalid('Use a single whole-body DXA device and protocol throughout the study.')
    report.update(model='Frozen v6 Tanita BIA portrait model', reference='two-visit DXA difference',
                  units='body-fat percentage points', matched_trials=comb(len(panel), k),
                  bootstrap_draws=fusion.REPS, minimum_test_n=fusion.MIN_N)
    report['unmatched_trials'] = report['matched_trials']*(report['matched_trials']-1)
    counts = {s: Counter(offered=0, missing=0, unsupported=0, retained=0) for s in SPLITS}
    accepted = {s: [] for s in SPLITS}
    for person in sorted(people):
        keys = people[person]
        split, sex = meta[person]
        counts[split]['offered'] += 1
        if any(visits[key]['photos'].get(a) is None for key in keys for a in panel):
            counts[split]['missing'] += 1
        elif any(None in visits[key]['scores'] for key in keys):
            counts[split]['unsupported'] += 1
        else:
            counts[split]['retained'] += 1
            accepted[split].append(person)
    report['coverage'] = counts

    def matrices(split):
        values = np.asarray([[visits[key]['scores'] for key in people[p]] for p in accepted[split]])
        target = np.asarray([refs[people[p][1]][2]-refs[people[p][0]][2] for p in accepted[split]])
        return values, target

    if not accepted['development'] or not accepted['test']:
        return dict(report, status='no_common_evaluation')
    best = development_choice(*matrices('development'))
    errors = losses(*matrices('test'), best, k)
    report['development_selected_setup'] = dict(height_code=panel[best][0], pose_code=panel[best][1])
    report['test'] = summary(errors, counts['test']['offered'])
    report['by_recorded_sex'] = {}
    for group in GROUPS:
        offered = sum(v == ('test', group) for v in meta.values())
        if offered:
            keep = np.array([meta[p][1] == group for p in accepted['test']])
            report['by_recorded_sex'][group] = summary(errors[keep], offered)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('images', type=Path)
    parser.add_argument('--photos', type=int, default=2)
    parser.add_argument('--confirm-paired', action='store_true')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--freeze', action='store_true')
    mode.add_argument('--references', type=Path)
    parser.add_argument('--expect-sha256')
    args = parser.parse_args()
    if bool(args.references) != bool(args.expect_sha256):
        parser.error('Use --references and --expect-sha256 together.')
    cv2.setNumThreads(1)
    try:
        data = evaluate(args.images, args.photos, confirmed=args.confirm_paired,
                        references=args.references, expected=args.expect_sha256)
        print(json.dumps(data, indent=2, allow_nan=False))
    except Invalid as exc:
        parser.exit(2, str(exc)+'\n')
    except (OSError, RuntimeError, TypeError, ValueError, KeyError, ImportError, AttributeError,
            ArithmeticError, csv.Error, cv2.error, Image.DecompressionBombError):
        parser.exit(2, 'Check local models, manifests and image files. No evaluation was saved.\n')


if __name__ == '__main__':
    main()
