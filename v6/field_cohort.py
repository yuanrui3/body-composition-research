"""Evaluate one nonstudio cohort from local stills and measured body fat.

Run from the project root using the pose environment.

    python -B v6/field_cohort.py private_cache/field/manifest.csv --confirm-paired-bia

The UTF-8 CSV must use this header in this order. Example with fictional data

    person_id,image,age,photo_visit,bia_visit,reference_pct,reference_method,device,cohort
    p001,photos/a.jpg,35,v1,v1,24.7,BIA,Tanita MC-780,field_a
    p002,photos/b.jpg,49,v3,v3,18.3,BIA,Tanita MC-780,field_a

Use one pseudonymous ID and one preselected photo per independent adult.
Use 1–64 ASCII letters, digits, hyphens or underscores for IDs, starting
with a letter or digit. IDs must be unique ignoring case.
Image paths stay beneath the manifest directory. Ages are in years and BIA
values in percent. Supply matching visit codes and one cohort and instrument.
The operator must verify provenance, pairing and independence. Duplicate
checks cannot detect separate photos of the same person under different IDs.
Exclude people from the original Movement_NoFace cohort. Keep all inputs private.
The report separates external testing of the studio fit and internal fivefold
validation of the new field fit. Never subtract errors from unmatched sets.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

import cv2
from PIL import Image

import field
import field_metrics
import fusion
import media


HEADER = ('person_id', 'image', 'age', 'photo_visit', 'bia_visit', 'reference_pct',
          'reference_method', 'device', 'cohort')


class ManifestError(ValueError):
    """Static explanations safe to display without paths, labels or identifiers."""


def _read(manifest):
    if manifest.is_symlink() or not manifest.is_file():
        raise ManifestError('Expected a local CSV file, without a symbolic link.')
    root = manifest.resolve(strict=True).parent
    rows, people, files, sources = [], set(), set(), set()
    with manifest.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != list(HEADER):
            raise ManifestError('Expected CSV header ' + ','.join(HEADER))
        for cells in reader:
            if len(cells) != len(HEADER) or not all(s.strip() for s in cells):
                raise ManifestError('Each row needs every field exactly once.')
            person, image, age, photo, visit, value, method, device, cohort = map(fusion.clean, cells)
            if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', person) or person.casefold() in people:
                raise ManifestError('Use one unique pseudonymous ID per adult.')
            people.add(person.casefold())
            sources.add((cohort, device))
            if photo != visit or method != 'BIA' or len(sources) != 1:
                raise ManifestError('Require matched visits, measured BIA, one device and one cohort.')
            try:
                fusion.number('age', age)
                target = fusion.number('reference_pct', value)
            except ValueError:
                raise ManifestError('Check adult ages and BIA percentages.') from None
            rel = Path(image)
            if rel.is_absolute() or '..' in rel.parts or ':' in image or '\\' in image:
                raise ManifestError('Images must use local relative paths.')
            path = (root / rel).resolve(strict=True)
            if not path.is_relative_to(root) or path.suffix.lower() not in media.PHOTOS or not path.is_file():
                raise ManifestError('Expected a still inside the manifest directory.')
            stat = path.stat()
            key = (stat.st_dev, stat.st_ino)
            if key in files:
                raise ManifestError('Repeated image file.')
            files.add(key)
            rows.append((person, path, target))
    if not rows:
        raise ManifestError('Empty manifest.')
    return rows


def study(manifest, *, confirmed=False):
    if confirmed is not True:
        raise ManifestError('Confirm independent adults outside the studio cohort, preselected stills and same-visit BIA.')
    rows = _read(Path(manifest))
    pose = media.make_pose()
    seen, rejected, profiles, single = set(), Counter(), [], []
    for _, path, _ in rows:
        rgb = media.photo(path)
        # Catch duplicate decoded inputs even when filenames or metadata differ.
        key = rgb.shape, hashlib.sha256(rgb.tobytes()).digest()
        if key in seen:
            raise ManifestError('Repeated image pixels.')
        seen.add(key)
        base, view = field.inspect(rgb, pose)
        single.append(base.get('widths'))
        profiles.append(view['widths'] if view['accepted'] else None)
        if not view['accepted']:
            rejected.update(set(view['reasons']))
    y = [r[2] for r in rows]
    evaluation = field_metrics.evaluate([r[0] for r in rows], y, profiles, single=single)
    return dict(scope='Independent transfer and within-cohort cross-validation. No individual estimates.',
                reference_method='BIA', units='percentage points, bias = estimate minus BIA',
                rejection_counts=dict(sorted(rejected.items())),
                frozen_studio_single=field_metrics.external_baseline(y, single),
                field_fivefold=evaluation)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--confirm-paired-bia', action='store_true',
                        help='I verified new adults outside Movement_NoFace, one photo each preselected without '
                             'labels, and measured BIA from the same visit as the photo.')
    args = parser.parse_args(argv)
    cv2.setNumThreads(1)
    try:
        report = study(args.manifest, confirmed=args.confirm_paired_bia)
        result = json.dumps(report, allow_nan=False, indent=2)
    except ManifestError as exc:
        print(json.dumps(dict(status='withheld', reason=str(exc))))
        return 2
    except (OSError, ValueError, RuntimeError, csv.Error, cv2.error, Image.DecompressionBombError):
        print(json.dumps(dict(status='withheld', reason='Check local CSV, stills and detector assets.')))
        return 2
    print(result)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
