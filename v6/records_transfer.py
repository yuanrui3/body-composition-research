"""Offline cross-cohort check of the v6 records baseline against two BIA devices.

Run with the original Movement_NoFace workbooks and the pinned Health&Gait
table from Zenodo record 14039922. No images or person-level outputs.
"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re

import numpy as np

import fusion


HEALTH_SHA256 = '6beffdaafd5531561e95d54e598a4dc4fa025d940e3d18c778155b5918c5e633'
HEALTH_COLUMNS = ('Age', 'Sex', 'Height', 'Weight', 'WaistC', 'Percentage_fat_mass')


def _health_rows(stream):
    """Follow the v4 complete adult selection. Health&Gait Sex=0 denotes female."""
    reader = csv.DictReader(stream)
    if any((reader.fieldnames or []).count(k) != 1 for k in ('ID', *HEALTH_COLUMNS)):
        raise ValueError('Invalid Health&Gait header')
    seen, rows = set(), []
    for row in reader:
        if None in row or None in row.values():
            raise ValueError('Invalid Health&Gait record width')
        key = row['ID'].strip().upper()
        if not re.fullmatch(r'PA[0-9]{3}', key) or key in seen:
            raise ValueError('Expected one Health&Gait row per participant')
        seen.add(key)
        if any(not row[k].strip() for k in HEALTH_COLUMNS):
            continue
        age, sex, h, w, waist, fat = (float(row[k].replace(',', '.')) for k in HEALTH_COLUMNS)
        if (sex in (0, 1) and 18 <= age <= 120 and 50 < h < 280 and 10 < w < 600
                and 0 < waist < 300 and 0 < fat < 100):
            rows.append((age, 1 - sex, h, w, waist, fat))
    return len(seen), rows


def _design(rows):
    # Use fusion.design for BMI, its square and interactions with reported sex.
    meta = np.array([fusion.design(dict(zip(fusion.META, r)), list(fusion.META)) for r in rows])
    _, _, h, _, waist, y = np.asarray(rows, float).T
    if not np.isfinite(waist).all() or (waist <= 0).any():
        raise ValueError('Invalid measured waist')
    return meta, np.column_stack((meta, waist, waist / h)), y


def _transfer(x, y, test):
    """The held-out device readings are unavailable to the fit and the gates."""
    fitted = fusion.fit(x, y, [])
    pred = fusion.apply(fitted, test)
    if not np.isfinite(pred).all():
        raise ValueError('Non-finite transferred prediction')
    inputs = ((test >= fitted['low']) & (test <= fitted['high'])).all(axis=1)
    outputs = (pred >= y.min()) & (pred <= y.max())
    return pred, inputs & outputs, dict(input_range=int((~inputs).sum()),
                                         output_range=int((inputs & ~outputs).sum()))


def _score(errors):
    return fusion.score(errors) if len(errors) >= fusion.MIN_N else dict(n=len(errors))


def direction(source, target):
    if min(len(source), len(target)) < fusion.MIN_N:
        raise ValueError('Insufficient cohort size')
    a, b, y = _design(source)
    u, v, reference = _design(target)
    p, keep, rejected = _transfer(a, y, u)
    q, keep_tape, rejected_tape = _transfer(b, y, v)
    e, t = p - reference, q - reference
    common = keep & keep_tape
    age = np.asarray(source)[:, 0]
    test_age = np.asarray(target)[:, 0]

    def contrast(mask):
        result = dict(records=_score(e[mask]), records_plus_waist=_score(t[mask]))
        if mask.sum() >= fusion.MIN_N:
            result['delta_mae'] = fusion.compare(t[mask], e[mask])
        return result

    return dict(train_n=len(source), target_n=len(target),
                outside_source_age=int(((test_age < age.min()) | (test_age > age.max())).sum()),
                rejections=dict(records=rejected, records_plus_waist=rejected_tape),
                all_target=contrast(np.ones(len(target), bool)),
                in_range=dict(records=_score(e[keep]), records_plus_waist=_score(t[keep_tape])),
                out_of_range_records=_score(e[~keep]),
                both_in_range=contrast(common))


def study(source, csv_path):
    from studio import cohort
    data = csv_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != HEALTH_SHA256:
        raise ValueError('Health&Gait measurements checksum mismatch')
    total, health = _health_rows(io.StringIO(data.decode('utf-8-sig'), newline=''))
    czech = [tuple(r[k] for k in ('age', 'female', 'h', 'w', 'waist', 'fat'))
             for r in cohort(source).values()]
    if (len(czech), total, len(health)) != (106, 398, 396):
        raise ValueError('Cohort selection differs from the original measurement study')
    return dict(
        scope='Records only. Separate cohorts and BIA devices. No image evaluation, linkage or DXA.',
        czech=dict(cohort='Movement_NoFace', device='Tanita MC-980', indexed=120, eligible=len(czech)),
        health=dict(cohort='Health&Gait', device='Tanita MC 780-P MA', indexed=total,
                    eligible=len(health), measurement_mirror_sha256=HEALTH_SHA256,
                    provenance='Paired_Study_v4 mirror matches patients_measures.csv from Zenodo record 14039922 byte for byte.'),
        protocol=dict(
            fields=list(fusion.META), design='v6 fusion.design with BMI terms and sex interactions',
            waist_control='Add measured waist in cm and waist divided by height',
            fit='Standardization and ridge regression on the source cohort alone',
            support='Source min and max of every design column and predicted value within source BIA range',
            units='percentage points', bias='prediction minus target BIA reading',
            delta_mae='records plus waist minus records on the same people',
            ci95=f'{fusion.REPS} target participant bootstrap draws conditional on the fitted source model',
            limitations='Cohort, device and measurement protocol effects cannot be separated.'),
        czech_to_health=direction(czech, health), health_to_czech=direction(health, czech))


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Directory containing the two original Czech workbooks')
    parser.add_argument('health_csv', type=Path, help='Health&Gait patients_measures.csv from Zenodo record 14039922')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = study(args.source, args.health_csv)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
