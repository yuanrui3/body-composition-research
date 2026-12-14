"""One-visit framing negative control, independent of the longitudinal DXA runner."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import capture
import angles_study
import calibration_study
import fusion
import portrait

KINDS = ('full', 'crop')


def drift(pool):
    """Two framings of exactly the same early and late frame pools."""
    if pool.shape != (2, 2, 2) or not np.isfinite(pool).all():
        raise ValueError('Require two framings, two periods and two different frames')
    early, late = pool[:, 0], pool[:, 1]
    single = np.abs(late[:, None, :, None]-early[None, :, None, :]).mean(axis=(2, 3))
    pairs = np.abs(late.mean(axis=1)[:, None]-early.mean(axis=1)[None, :])
    return dict(full_to_full=pairs[0, 0], crop_to_crop=pairs[1, 1],
                full_to_crop=pairs[1, 0], crop_to_full=pairs[0, 1],
                single_matched=single.trace()/2, single_switched=single[::-1].trace()/2,
                pair_matched=pairs.trace()/2, pair_switched=pairs[::-1].trace()/2)


def summarize(subset, offered):
    summary = dict(offered=int(offered), n=len(subset))
    if len(subset) < 15:
        return summary
    vals = {key: np.array([row[key] for row in subset]) for key in subset[0]}
    contrasts = [('pair_matched', 'pair_switched'), ('single_matched', 'single_switched'),
                 ('pair_matched', 'single_matched'), ('pair_switched', 'single_matched')]
    summary['mean_absolute_drift'] = {k: float(v.mean()) for k, v in vals.items()}
    summary['paired_difference'] = {a+'_minus_'+b: fusion.interval(vals[a]-vals[b])
                                    for a, b in contrasts}
    return summary


def evaluate(rows, source):
    records = capture.studio.cohort(source)
    order = sorted(records, key=lambda k: sha256(('paired3/'+k).encode()).digest())
    y = np.asarray([records[k]['fat'] for k in order])
    female = np.asarray([records[k]['female'] for k in order])
    if (len(rows) != len(y) or len(y) != 106 or sum(map(len, rows)) != 3476
            or set(female) != {0, 1} or female.sum() != 51):
        raise ValueError('Unexpected studio sample')
    flat = [(i, t, k, frame['full']['primary'], row['portrait'])
            for i, frames in enumerate(rows) for t, frame in enumerate(frames)
            for k, row in frame.items() if row['portrait'] is not None]
    people, times, kinds, primary, features = map(np.asarray, zip(*flat))
    p, ok, _, _, fitted = angles_study.predictions(features, people, y, primary)
    original = portrait.load(portrait.WEIGHTS)
    if any(not np.allclose(v, original[k], rtol=0, atol=1e-9) for k, v in fitted.items()):
        raise ValueError('Unexpected v6 fit')
    eligible = [{k: [] for k in KINDS} for _ in rows]
    for j in np.flatnonzero(ok):
        eligible[people[j]][kinds[j]].append((times[j], p[j]))
    old = json.loads((portrait.WEIGHTS.parent/'calibration.json').read_text())
    for k in KINDS:
        effect = calibration_study.count_effect(eligible, k)
        ref = old['matched_group_sizes'][k]
        if (effect['n'] != ref['n'] or any(abs(effect['per_set'][n]['mean_absolute_shift']-
                ref['per_set'][n]['mean_absolute_shift']) > 1e-9 for n in ('1', '2', '3', '4'))):
            raise ValueError('Original frame-pool check failed')
    retained = {}
    for i, item in enumerate(eligible):
        maps = [dict(item[k]) for k in KINDS]
        common = sorted(maps[0].keys() & maps[1].keys())
        if len(common) >= 4:
            windows = (common[:2], common[-2:])
            retained[i] = drift(np.array([[[m[t] for t in w] for w in windows] for m in maps]))
    report = dict(protocol='v10-framing-negative-control-1', visits_per_adult=1,
                  units='BIA percentage points', longitudinal_validation=False,
                  comparison='Full vs crop on identical frame times in a single recording',
                  bootstrap_draws=fusion.REPS, all=summarize(list(retained.values()), len(y)))
    stats = report['all']['mean_absolute_drift']
    for a, b in (KINDS, KINDS[::-1]):
        ref = old['matched_framing'][a+'_changed_vs_consistent']
        if (ref['n'] != len(retained) or abs(stats[a+'_to_'+b]-ref['first']) > 1e-9
                or abs(stats[a+'_to_'+a]-ref['second']) > 1e-9):
            raise ValueError('Original matched-framing check failed')
    for code, name in enumerate(['men', 'women']):
        report[name] = summarize([v for i, v in retained.items() if female[i] == code],
                                 (female == code).sum())
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--out', type=Path, default=HERE/'framing.json')
    args = parser.parse_args()
    result = evaluate(capture.dataset(args.source, args.jobs), args.source)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
