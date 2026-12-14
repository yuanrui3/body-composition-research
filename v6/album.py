"""Pool independent local files supplied by the caller for one adult at one visit."""
import hashlib
from pathlib import Path

import numpy as np

import anatomy
import field
import guard
import media


FAILURES = {
    **anatomy.FAILURES,
    **field.FAILURES,
    'duplicate_input': 'A repeated file or identical decoded pixels count only once.',
    'too_few_distinct_usable_files': 'At least two different files must pass the quality checks.',
    'album_model_requires_stills': 'Multiple or mixed clips support geometry diagnostics only.',
    'all_stills_must_be_distinct_and_usable': 'A research estimate requires every photo to pass independently.',
    'studio_frame_format_required': 'All research photos must decode to the original 960 by 540 format.',
    'studio_protocol_required': 'Research estimates require the original studio protocol.',
    'no_paired_field_validation': 'No matched field cohort is available for a body-fat estimate.',
    'unsupported_album_size': 'This number of photos has no supported held-out comparison.',
    'outside_training_range': 'A required photo falls outside the fitted width ranges.',
    'outside_reference_range': 'The predicted value falls outside the measured training range.',
}


def _measure(path, pose, field_photo, details):
    """Fingerprint exactly the decoded pixels used. Never write fingerprints to disk."""
    digest = hashlib.sha256()

    def record(rgb):
        digest.update(str(rgb.shape).encode('ascii'))
        digest.update(np.ascontiguousarray(rgb))

    if path.suffix.lower() in media.PHOTOS:
        rgb = media.photo(path)
        record(rgb)
        view = (field.assess(rgb, pose, details=details) if field_photo
                else anatomy.assess(media.observe(rgb, pose)))
        return view, rgb.shape[:2] == (540, 960), digest.digest()

    views = []
    for rgb in media.frames(path):
        record(rgb)
        views.append(anatomy.assess(media.observe(rgb, pose)))
    profiles, qc = anatomy.pool(views)
    qc['accepted'] = 'video' in profiles
    if qc['accepted']:
        qc['widths'] = profiles['video']
    if details:
        qc['views'] = [{k: v for k, v in row.items() if k != 'widths'} for row in views]
    return qc, False, digest.digest()


def _geometry(profiles):
    """A clip contributes one pooled profile regardless of duration."""
    widths = np.asarray(profiles, float)
    n = len(widths)
    if n < 2 or widths.shape != (n, 6) or not np.isfinite(widths).all() or np.any(widths <= 0):
        raise ValueError('Invalid width profile')
    # In each band, the gap after the i-th sorted value occurs in i*(n-i)
    # pairwise distances. Avoid allocating an n-by-n array.
    gaps = np.diff(np.sort(widths, axis=0), axis=0)
    i = np.arange(1, n)
    difference = (i * (n-i)) @ gaps / (n*(n-1)/2)
    return dict(visible_widths_per_shoulder_span=widths.mean(axis=0).round(5).tolist(),
                mean_pairwise_band_difference=difference.round(5).tolist(),
                max_band_range=round(float(np.ptp(widths, axis=0).max()), 5))


def analyze_album(paths, *, research=False, studio=False, metadata=None, face_check=False,
                  details=False, pose=None, field_photo=False, best_photo=False):
    """Combine one vote per file. The caller is responsible for session membership."""
    paths = [Path(p) for p in paths]
    if len(paths) < 2 or any(not p.is_file() or p.suffix.lower() not in media.PHOTOS | media.VIDEOS
                             for p in paths):
        raise ValueError('Expected multiple local photos or videos')
    if field_photo and studio:
        return dict(kind='album', status='withheld', reasons=['field_and_studio_are_exclusive'])
    if face_check or metadata is not None:
        return dict(kind='album', status='withheld', reasons=['face_and_metadata_are_single_file_only'])
    stills = all(path.suffix.lower() in media.PHOTOS for path in paths)
    if best_photo and (field_photo or not stills):
        return dict(kind='album', status='withheld', reasons=['best_photo_requires_single_scale_stills'])
    if pose is None:
        pose = media.make_pose()
    seen_files, seen_pixels = set(), set()
    inputs, profiles, ranking = [], [], []
    studio_size = True
    for path in paths:
        kind = 'photo' if path.suffix.lower() in media.PHOTOS else 'video'
        stat = path.stat()
        file_id = stat.st_dev, stat.st_ino
        duplicate = file_id in seen_files
        if not duplicate:
            view, size_ok, pixels = _measure(path, pose, field_photo, details)
            duplicate = (kind, pixels) in seen_pixels
            seen_files.add(file_id)
            seen_pixels.add((kind, pixels))
        if duplicate:
            inputs.append(dict(kind=kind, accepted=False, reasons=['duplicate_input']))
            continue
        studio_size &= size_ok
        if view['accepted']:
            if stills and not field_photo:
                ranking.append((view['quality'], len(inputs)+1, len(profiles)))
            profiles.append(view['widths'])
        summary = {k: v for k, v in view.items()
                   if k != 'widths' and (details or k in ('accepted', 'reasons', 'warnings'))}
        inputs.append(dict(kind=kind, **summary))

    issues = []
    if any('multiple_people' in row['reasons'] for row in inputs):
        issues.append('multiple_people')
    if len(profiles) < 2:
        issues.append('too_few_distinct_usable_files')
    qc = dict(accepted=not issues, submitted=len(paths), usable=len(profiles), inputs=inputs,
              duplicates=sum('duplicate_input' in item['reasons'] for item in inputs))
    out = dict(kind='album', diagnostics=qc)
    if field_photo:
        out['protocol'] = 'field_album'

    def finish(status, reasons, **extra):
        codes = [r for row in inputs for r in row['reasons']] + reasons
        explanations = {c: FAILURES[c] for c in codes if c in FAILURES}
        if explanations:
            out['quality_explanations'] = explanations
        return dict(out, status=status, reasons=reasons, **extra)

    if issues:
        return finish('withheld', issues)
    if ranking:
        _, number, index = max(ranking, key=lambda row: row[0])
        qc['best_photo_input'] = number
        out['strategy'] = 'best_photo' if best_photo else 'mean_profile'
    out.update(_geometry(profiles))
    if research is not True:
        return finish('quality_check_only', ['research_not_enabled'])
    if field_photo or studio is not True:
        return finish('withheld', ['no_paired_field_validation' if field_photo else 'studio_protocol_required'])
    if any(item['kind'] == 'video' for item in inputs):
        return finish('withheld', ['album_model_requires_stills'])
    if len(profiles) != len(paths):
        return finish('withheld', ['all_stills_must_be_distinct_and_usable'])
    if not studio_size:
        return finish('withheld', ['studio_frame_format_required'])
    if best_photo:
        # Select by technical quality before checking model support. Never
        # search for another photo just because a range check failed.
        return finish(**guard.infer(profiles[index], 'photo', studio=studio, research=research))
    from multiview import infer_album
    return finish(**infer_album(profiles, studio=studio, research=research))
