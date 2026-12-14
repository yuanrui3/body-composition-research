"""Inspect one file or combine local files from one adult at one visit.

The caller supplies the grouping. No identity matching is performed.
The standard research output requires --studio and --research. The separate
portrait experiment compares independent predictions without claiming field accuracy.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import cv2
from PIL import Image

import anatomy
import field
import guard
import media
from album import analyze_album


def _face(rgb):
    import face
    # Optional diagnostic, on one still only. Do not store crops or face coordinates.
    f = face.features(rgb)
    return dict(status=f['status'], face_ratio=f['face_ratio'], used_for_estimate=False)


def analyze(path, *, research=False, studio=False, metadata=None, face_check=False,
            details=False, weights_path=None, pose=None, field_photo=False):
    path = Path(path)
    if not path.is_file():
        raise ValueError('Missing local input')
    suffix = path.suffix.lower()
    if suffix not in media.PHOTOS | media.VIDEOS:
        raise ValueError('Unsupported format')
    if field_photo and (studio or suffix not in media.PHOTOS):
        return dict(status='withheld', reasons=['field_requires_nonstudio_still'])
    if pose is None:
        pose = media.make_pose()
    if suffix in media.PHOTOS:
        kind = 'photo'
        rgb = media.photo(path)
        view = (field.assess(rgb, pose, details=details) if field_photo
                else anatomy.assess(media.observe(rgb, pose)))
        profile = view.get('widths')
        quality = {k: v for k, v in view.items() if k != 'widths'}
        if face_check:
            if 'multiple_people' in quality['reasons']:
                quality['face_diagnostic'] = dict(status='ambiguous_subject', face_ratio=None,
                                                  used_for_estimate=False)
            else:
                quality['face_diagnostic'] = _face(rgb)
        geometry_ok = rgb.shape[:2] == (540, 960)
    else:
        kind = 'video'
        geometry_ok, views = True, []
        best_rgb, rank = None, -1
        for rgb in media.frames(path):
            geometry_ok &= rgb.shape[:2] == (540, 960)
            view = anatomy.assess(media.observe(rgb, pose))
            views.append(view)
            if face_check and view['accepted'] and view['quality'] > rank:
                best_rgb, rank = rgb, view['quality']
        profiles, quality = anatomy.pool(views)
        profile = profiles.get('video')
        quality.update(accepted=profile is not None, fps=media.FPS, limit_seconds=media.SECONDS)
        if 'best_frame' in quality:
            quality['best_view_metrics'] = views[quality['best_frame']]['metrics']
        if details:
            quality['views'] = [{k: v for k, v in view.items() if k != 'widths'}
                                for view in views]
        if face_check and best_rgb is not None and profile is not None:
            quality['face_diagnostic'] = _face(best_rgb)

    if profile is None:
        inference = dict(status='withheld', reasons=quality['reasons'])
    elif field_photo:
        inference = dict(status='withheld' if research else 'quality_check_only',
                         reasons=['no_paired_field_validation'],
                         warning='Repeatable visible widths only. No measured field cohort for BIA.')
    elif studio and research and not geometry_ok:
        inference = dict(status='withheld', reasons=['studio_frame_format_required'])
    else:
        inference = guard.infer(profile, kind, studio=studio, research=research,
                                metadata=metadata, weights_path=weights_path)
    out = dict(kind=kind, **inference, diagnostics=quality)
    if field_photo:
        out['protocol'] = 'field_photo'
    if profile is not None:
        out['visible_widths_per_shoulder_span'] = [round(v, 5) for v in profile]
    codes = (list(quality['reasons']) + list(quality.get('frame_rejections', {}))
             + list(quality.get('rejections_by_size', {})))
    if codes:
        explanations = {**anatomy.FAILURES, **field.FAILURES}
        out['quality_explanations'] = {c: explanations[c] for c in codes}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', nargs='+', type=Path, help='Photos or clips of the same upright adult at one visit')
    parser.add_argument('--details', action='store_true', help='Show checks per video frame or photo size')
    parser.add_argument('--face', action='store_true', help='Optional face edge diagnostic for one file only')
    parser.add_argument('--best-photo', action='store_true',
                        help='Select the highest-quality still from several single-scale photos')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--field', action='store_true',
                      help='Check stills at five sizes. Clips in an album keep standard pooling. Geometry only.')
    mode.add_argument('--studio', action='store_true',
                      help='Confirm original 16:9 protocol, fitted dark sportswear, one adult, static camera')
    mode.add_argument('--portrait-study', action='store_true',
                      help='Study one or two distinct stills independently with the crop-trained model. '
                           'Use --research for experimental scores. No field validation.')
    mode.add_argument('--view-study', action='store_true',
                      help='Independent portrait and exploratory lower-outline study on local stills')
    mode.add_argument('--calibrate', action='store_true',
                      help='One private JSON file with dated portraits of one adult and a measured BIA '
                           'baseline. Add --research for experimental follow-up estimates.')
    parser.add_argument('--same-session', action='store_true',
                        help='Group --view-study photos of one adult from one visit. '
                             'Only supported portraits enter the optional mean.')
    parser.add_argument('--research', action='store_true', help='Request experimental Tanita BIA output')
    parser.add_argument('--metadata', nargs=4, type=float, metavar=('AGE', 'FEMALE_0_OR_1', 'CM', 'KG'),
                        help='Supplied measurements for one file only. Omit if unknown.')
    args = parser.parse_intermixed_args(argv)
    cv2.setNumThreads(2)
    try:
        options = dict(research=args.research, studio=args.studio, metadata=args.metadata,
                       face_check=args.face, details=args.details, field_photo=args.field)
        if args.same_session and (not args.view_study or len(args.input) < 2):
            parser.error('--same-session requires --view-study and two or more photos')
        if args.calibrate:
            if args.face or args.best_photo or args.metadata is not None or len(args.input) != 1:
                parser.error('--calibrate takes one local visit manifest, without other personal data')
            import calibration
            try:
                result = calibration.analyze(args.input[0], research=args.research, details=args.details)
            except calibration.InvalidVisit as exc:
                print(json.dumps(dict(status='withheld', reasons=[str(exc)])))
                return 2
        elif args.view_study:
            if args.face or args.best_photo or args.metadata is not None:
                parser.error('The view study accepts stills without personal records or face analysis')
            import angles
            result = angles.analyze_many(args.input, research=args.research,
                                         same_session=args.same_session, details=args.details)
        elif args.portrait_study:
            if args.face or args.best_photo or args.metadata is not None or len(args.input) > 2:
                parser.error('The portrait study accepts one or two independent stills only')
            import portrait
            result = portrait.compare(args.input, research=args.research, details=args.details)
        elif len(args.input) == 1:
            if args.best_photo:
                parser.error('--best-photo requires at least two photos')
            result = analyze(args.input[0], **options)
        else:
            result = analyze_album(args.input, best_photo=args.best_photo, **options)
    except (OSError, ValueError, subprocess.SubprocessError, cv2.error, Image.DecompressionBombError):
        print(json.dumps(dict(status='withheld', reasons=['local_input_or_detector_error'],
                              help='Check local file, format, FFmpeg, and installed pose assets.')))
        return 2
    print(json.dumps(result, allow_nan=False, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
