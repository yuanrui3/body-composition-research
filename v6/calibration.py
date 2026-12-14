"""Measured-baseline experiment for one adult. Read local inputs without saving a profile."""
from datetime import date
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import guard
import media
import portrait


class InvalidVisit(ValueError):
    """Only static error codes may leave the CLI."""


def unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise InvalidVisit('duplicate_manifest_key')
    return obj


def _read(path):
    """Visit order comes from the manifest. Measurements may never relabel another visit."""
    if path.is_symlink() or not path.is_file() or path.suffix.lower() != '.json':
        raise InvalidVisit('local_json_required')
    root = path.resolve(strict=True).parent
    data = json.loads(path.read_text(encoding='utf-8-sig'), object_pairs_hook=unique_fields)
    if (not isinstance(data, dict) or set(data) != {'one_adult', 'visits'}
            or data['one_adult'] is not True or not isinstance(data['visits'], list)
            or not data['visits']):
        raise InvalidVisit('expected_one_adult_visits')
    visits, files = [], set()
    previous, device = None, None
    for entry in data['visits']:
        if (not isinstance(entry, dict) or set(entry) not in (
                {'date', 'photos'}, {'date', 'photos', 'measurement'})
                or not isinstance(entry['photos'], list) or not entry['photos']):
            raise InvalidVisit('expected_dated_photos')
        try:
            day = date.fromisoformat(entry['date'])
        except (ValueError, TypeError):
            raise InvalidVisit('invalid_visit_date') from None
        if day.isoformat() != entry['date'] or (previous is not None and day <= previous):
            raise InvalidVisit('use_distinct_dates_in_order')
        previous = day
        value = None
        measurement = entry.get('measurement')
        if measurement is not None:
            if (not isinstance(measurement, dict)
                    or set(measurement) != {'date', 'method', 'device', 'measured_pct'}
                    or measurement['method'] != 'BIA' or measurement['date'] != entry['date']
                    or not isinstance(measurement['device'], str) or not measurement['device'].strip()):
                raise InvalidVisit('same_visit_measured_bia_required')
            current = measurement['device'].strip().casefold()
            if device is not None and current != device:
                raise InvalidVisit('use_one_bia_device')
            device = current
            number = measurement['measured_pct']
            if type(number) not in (int, float) or not 0 < number < 100:
                raise InvalidVisit('invalid_measured_pct')
            value = float(number)
        paths = []
        for name in entry['photos']:
            if (not isinstance(name, str) or not name or ':' in name or '\\' in name
                    or Path(name).is_absolute() or '..' in Path(name).parts):
                raise InvalidVisit('local_relative_stills_required')
            photo = (root / name).resolve(strict=True)
            if (not photo.is_relative_to(root) or not photo.is_file()
                    or photo.suffix.lower() not in media.PHOTOS):
                raise InvalidVisit('local_relative_stills_required')
            stat = photo.stat()
            inode = (stat.st_dev, stat.st_ino)
            if inode in files:
                raise InvalidVisit('duplicate_input')
            files.add(inode)
            paths.append(photo)
        visits.append((paths, value))
    return visits


def visit_scores(paths, pose, model, seen, details):
    """Only supported portraits vote. Duplicates anywhere in the series invalidate it."""
    scores, used, diagnostics = [], [], []
    for i, path in enumerate(paths, 1):
        rgb = media.photo(path)
        key = (rgb.shape, sha256(np.ascontiguousarray(rgb)).digest())
        if key in seen:
            raise InvalidVisit('duplicate_input')
        seen.add(key)
        view = portrait.measure(rgb, pose)
        if 'multiple_people' in view['reasons']:
            raise InvalidVisit('multiple_people')
        x = portrait.design(view)
        reasons = list(view['reasons'])
        if x is None:
            reasons = reasons or ['incomplete_geometry']
        elif model is None:
            used.append(i)
        else:
            value, issue = portrait.supported_score(model, x)
            if issue:
                reasons = [issue]
            else:
                used.append(i)
                scores.append(value)
        diagnostics.append(dict(input=i, passed_sizes=view['passed'], reasons=reasons))
    info = dict(offered=len(paths), eligible=len(used), eligible_inputs=used)
    if details:
        info['checks'] = diagnostics
    if len(used) < 2:
        info['reasons'] = ['need_two_supported_portraits']
    return np.asarray(scores), info


def correction(baseline, later, measured, limits):
    """Return a prediction without accepting or inspecting any later measurement."""
    lo, hi = limits
    if not lo <= measured <= hi:
        return None, 'baseline_outside_reference_range'
    delta = later-baseline
    value = measured+delta
    if not lo <= value <= hi:
        return None, 'adjusted_outside_reference_range'
    return value, None


def _tracking(means, references, limits, visits, checks):
    """Work entirely at full precision, with one fixed offset across all follow-ups."""
    start = means[0]
    measured = references[0]
    if measured is None:
        return 'missing_measured_baseline'
    if start is None:
        return 'insufficient_baseline_portraits'
    _, reason = correction(start, start, measured, limits)
    if reason:
        return reason
    visits[0].update(role='baseline', measured_bia_pct=measured,
                     offset_pp=round(measured-start, 3))
    for i, later in enumerate(means[1:], 1):
        row = visits[i]
        row['role'] = 'follow_up'
        if later is None:
            continue
        adjusted, reason = correction(start, later, measured, limits)
        if reason:
            row['reasons'] = [reason]
            continue
        row.update(experimental_adjusted_bia_pct=round(adjusted, 2),
                   photo_change_pp=round(later-start, 3))
        # Only score after making a prediction. Never update the baseline or the model.
        target = references[i]
        if target is not None:
            checks.append((adjusted-target, later-target, measured-target))
            row['held_out_check'] = dict(
                measured_bia_pct=target, measured_change_pp=round(target-measured, 3),
                adjusted_error_pp=round(adjusted-target, 3),
                raw_error_pp=round(later-target, 3), unchanged_error_pp=round(measured-target, 3))
    return None


def analyze(path, *, research=False, details=False, pose=None):
    manifest = _read(Path(path))
    try:
        model = portrait.load(portrait.WEIGHTS) if research is True else None
    except OSError:
        raise InvalidVisit('weights_unavailable') from None
    except (ValueError, TypeError, ArithmeticError, KeyError):
        raise InvalidVisit('incompatible_weights') from None
    if pose is None:
        pose = media.make_pose()
    means, visits, seen = [], [], set()
    for i, (paths, _) in enumerate(manifest, 1):
        scores, info = visit_scores(paths, pose, model, seen, details)
        mean = float(scores.mean()) if len(scores) >= 2 else None
        if mean is not None:
            info.update(raw_portrait_mean_pct=round(mean, 2), spread_pp=round(float(np.ptp(scores)), 3))
        visits.append(dict(visit=i, **info))
        means.append(mean)
    result = dict(protocol='measured_baseline', visits=visits, longitudinally_validated=False,
                  field_validated=False, status='quality_check_only')
    if research is not True:
        return result
    checks = []
    problem = _tracking(means, [value for _, value in manifest], model['reference_range'], visits, checks)
    result.update(model_reference=guard.REFERENCE,
                  warning='One measured BIA baseline shifts the level only. Changes in photo scores '
                          'may come from pose or framing. Real change tracking is unvalidated.')
    if problem:
        return dict(result, status='withheld', reasons=[problem])
    count = sum('experimental_adjusted_bia_pct' in row for row in visits)
    if checks:
        mae = np.abs(checks).mean(axis=0)
        result['held_out_mae_pp'] = {key: round(float(error), 3)
                                     for key, error in zip(('adjusted', 'raw', 'unchanged'), mae)}
    return dict(result, status='research_only' if count else 'baseline_only',
                adjusted_followups=count, measured_checks=len(checks))
