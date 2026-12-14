"""Estimate apparent change under a shared BIA reference, never real longitudinal accuracy."""
import argparse
from itertools import combinations, product
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np

import angles_study
import calibration
import fusion
import paired
import portrait
from extract import extract


def select(earlier, later, size):
    """Entries are (original frame index, prediction). No crop may bridge the split."""
    if len(earlier) < size or len(later) < size:
        return None
    first, last = earlier[:size], later[-size:]
    if first[-1][0] >= last[0][0]:
        return None
    return float(np.mean([p for _, p in first])), float(np.mean([p for _, p in last]))


def control(eligible, y, folds, models, start, end, size):
    """Each adult has one trial. Include range failures in the drift analysis."""
    records = {}
    for i, options in enumerate(eligible):
        pair = select(options[start], options[end], size)
        if pair is None:
            continue
        before, after = pair
        reference = y[i]
        shifted, problem = calibration.correction(before, after, reference,
                                                   models[folds[i]]['reference_range'])
        if shifted is not None and not np.isclose(shifted-reference, after-before):
            raise ValueError('Mismatch with the measured-baseline calculation')
        records[i] = (after-reference, after-before, problem is None)
    return records


def summarize(records):
    participants = sorted(records)
    n = len(participants)
    info = dict(n=n, supported=sum(int(r[2]) for r in records.values()))
    if n < fusion.MIN_N:
        return info
    raw, shift, ok = np.array([records[i] for i in participants]).T
    delta = abs(shift)
    info.update(raw_mae=float(abs(raw).mean()), mean_absolute_shift=float(delta.mean()),
                mean_shift=float(shift.mean()), median_absolute_shift=float(np.median(delta)),
                p90_absolute_shift=float(np.quantile(delta, .90)),
                fraction_over_two=float((delta > 2).mean()), fraction_over_one=float((delta > 1).mean()),
                absolute_shift_interval=fusion.interval(delta),
                folds=np.bincount(np.asarray(participants) % 5, minlength=5).tolist())
    if info['supported'] >= fusion.MIN_N:
        info['supported_mean_absolute_shift'] = float(delta[ok.astype(bool)].mean())
    return info


def contrast(first, second):
    result = dict(n=len(first))
    if len(first) >= fusion.MIN_N:
        a, b = np.array(first), np.array(second)
        result.update(first=float(a.mean()), second=float(b.mean()), first_minus_second=fusion.interval(a-b))
    return result


def count_effect(eligible, kind):
    """Choose 1–4 from the same early and late sets. The unit of analysis is the person."""
    pools = [item[kind] for item in eligible if len(item[kind]) >= 8]
    out = dict(n=len(pools))
    if len(pools) < fusion.MIN_N:
        return out
    data = np.array([[v for _, v in (pool[:4]+pool[-4:])] for pool in pools])
    loss, output = {}, {}
    for k in range(1, 5):
        choices = np.array(list(combinations(range(4), k)))
        early = data[:, choices].mean(2)
        late = data[:, choices+4].mean(2)
        shifts = abs(late[:, None, :]-early[:, :, None])
        loss[k] = shifts.mean((1, 2))
        output[str(k)] = dict(combinations_per_person=len(choices)**2,
                              mean_absolute_shift=float(loss[k].mean()),
                              fraction_over_two=float((shifts > 2).mean()))
    for k in (1, 3, 4):
        output[str(k)]['change_vs_two'] = fusion.interval(loss[k]-loss[2])
    return dict(out, per_set=output)


def framing_effect(eligible, kind, alternate):
    """Hold frame times fixed when comparing a change of framing to consistent framing."""
    same, changed = [], []
    for item in eligible:
        other = dict(item[alternate])
        common = [(t, v) for t, v in item[kind] if t in other]
        pair = select(common, common, 2)
        if pair is None:
            continue
        start, end = pair
        new_end = np.mean([other[t] for t, _ in common[-2:]])
        same.append(abs(end-start))
        changed.append(abs(new_end-start))
    return contrast(changed, same)


def evaluate(rows, y):
    n_frames = sum(map(len, rows))
    if (len(rows), len(y), n_frames) != (106, 106, 3476):
        raise ValueError('Unexpected control population')
    flat = [(i, j, kind, f['full']['primary'], r['original']) for i, frames in enumerate(rows)
            for j, f in enumerate(frames) for kind, r in f.items() if r['original'] is not None]
    people, frames, kinds, primary, features = map(np.asarray, zip(*flat))
    p, ok, _, models, fitted = angles_study.predictions(features, people, y, primary)
    original = portrait.load(portrait.WEIGHTS)
    if any(not np.allclose(value, original[key], rtol=0, atol=1e-9) for key, value in fitted.items()):
        raise ValueError('Unexpected portrait fit')
    folds = np.arange(len(y)) % 5
    eligible = [dict(full=[], crop=[]) for _ in rows]
    for index in np.flatnonzero(ok):
        eligible[people[index]][kinds[index]].append((frames[index], p[index]))
    trials = {a+'_to_'+b: control(eligible, y, folds, models, a, b, 2)
              for a, b in product(('crop', 'full'), repeat=2)}
    counts = {kind: count_effect(eligible, kind) for kind in ('full', 'crop')}
    comparisons = {a+'_changed_vs_consistent': framing_effect(eligible, a, b)
                   for a, b in [('full', 'crop'), ('crop', 'full')]}
    return dict(**paired.SOURCE, participants=len(rows), sampled_frames=n_frames,
                reference_visits_per_person=1, longitudinally_validated=False,
                design='Earliest two versus latest two eligible captures, disjoint in time, same recording.',
                units='BIA percentage points. Fractions are on the 0 to 1 scale.',
                unchanged_baseline_mae_by_construction=0.0,
                conditions={k: summarize(v) for k, v in trials.items()},
                matched_group_sizes=counts, matched_framing=comparisons)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        with TemporaryDirectory() as tmp:
            cache = Path(tmp)
            extract(args.source/'Movement_NoFace.rar', cache/'movies')
            rows, targets = angles_study.collect(args.source, cache, args.jobs)
        result = evaluate(rows, targets)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out/'calibration.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    except (OSError, ValueError, subprocess.SubprocessError, cv2.error, RuntimeError):
        parser.exit(2, 'Check studio sources, local detector and output folder.\n')


if __name__ == '__main__':
    main()
