"""Local v8 study on stills. Numerical comparisons require one adult at one visit."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

import views
import bodym
import pooling
import sets
import uncertainty
import fusion
import guard
import hybrid
import media
import portrait
import run as v7

RESULTS = Path(__file__).resolve().parent/'results'


def load(directory=RESULTS):
    """Use the models corresponding to the paired evidence. No field intervals."""
    report = json.loads((directory/'experiment.json').read_text())
    path = directory/'joint_weights.json'
    m = json.loads(path.read_text())
    names = list(pooling.fields((*hybrid.FIELDS, *bodym.FIELDS)))
    if (report['protocol'] != 'v8-studio-1' or report['field_validated'] is not False
            or report['joint_sha256'] != hybrid.digest(path)
            or m['schema'] != 'v8-joint-1' or m['fields'] != names or m['research_only'] is not True
            or m['field_validated'] is not False or m['reference'] != 'Tanita MC-980 BIA'
            or m['v7_sha256'] != hybrid.digest(hybrid.WEIGHTS)
            or m['bodym_sha256'] != hybrid.digest(bodym.WEIGHTS)):
        raise ValueError('Incompatible v8 models')
    joint = m['joint']
    for k in ('coef', 'center', 'scale', 'low', 'high'):
        joint[k] = guard._vector(joint[k], len(names))
    lo, hi = guard._vector(joint['reference_range'], 2)
    if (np.any(joint['scale'] <= 0) or np.any(joint['low'] > joint['center'])
            or np.any(joint['high'] < joint['center']) or not 0 < lo <= joint['intercept'] <= hi < 100
            or not fusion.MIN_N <= joint['n'] <= report['n']):
        raise ValueError('Invalid joint coefficients')
    for kind in sets.KINDS:
        for k in ('v7','joint'):
            uncertainty.validate(m['correction'][kind][k])
        for panel, arms in [('v7_cal_supported', ('v7_cal',)), ('joint_supported', ('joint','joint_cal'))]:
            evidence = report[kind][panel]
            if (not fusion.MIN_N <= evidence['n'] <= report['n'] or any(
                    not -100 < evidence['delta'][arm+'-training_mean']['ci95'][1] < 0 for arm in arms)):
                raise ValueError('Insufficient validation')
    return (portrait.load(portrait.WEIGHTS), *hybrid.load()), bodym.load(), m


def session(rows, models, framing):
    """Use unrounded v7 scores. Extra joint bounds do not veto the baseline."""
    for issue in ('multiple_people','duplicate_input'):
        if any(issue in r['reasons'] for r in rows):
            return dict(status='withheld', reasons=[issue])
    old, anatomy, model = models
    chosen, estimates, excluded = [], [], []
    for i, row in enumerate(rows):
        info, pair = v7.scores(dict(row,recovered=False,retry=None),old)
        if pair is None:
            excluded.append(dict(input=i+1,reasons=info['reasons']))
        else:
            chosen.append(i)
            estimates.append(pair[1])
    if len(chosen) < 2:
        return dict(status='withheld', reasons=['need_two_supported_portraits'], excluded=excluded)
    def matrix(key):
        return np.asarray([rows[i][key] for i in chosen])
    contour = matrix('contour')
    x = np.c_[hybrid.design(matrix('portrait'),contour,old[2]), bodym.encode(anatomy,contour)]
    q, pose, h = matrix('technical'), matrix('pose'), np.asarray(estimates)
    features = pooling.design(x,q,pose)
    diag = sets.diagnostics(q,pose,h)
    joint = model['joint']
    base, raw = float(h.mean()), float(fusion.apply(joint,features))
    output = dict(status='research_only', reasons=[], excluded=excluded,
                  used_inputs=[i+1 for i in chosen], v7_pct=round(base,2),
                  v7_calibrated_pct=None, joint_pct=None, joint_calibrated_pct=None)
    for key, score, params in [('v7',base,old[1]), ('joint',raw,joint)]:
        if key == 'joint':
            if not sets.accepts(joint,features,raw):
                output['reasons'].append('outside_joint_support')
                continue
            output['joint_pct'] = round(raw,2)
        adjusted, _ = uncertainty.predict(model['correction'][framing][key],[score],[diag])
        lo, hi = params['reference_range']
        if lo <= adjusted[0] <= hi:
            output[key+'_calibrated_pct'] = round(float(adjusted[0]),2)
        else:
            output['reasons'].append(key+'_calibration_outside_reference_range')
    return output


def analyze(paths, *, research=False, same_session=False, framing=None, detector=None):
    paths = list(map(Path,paths))
    if not paths or any(not p.is_file() or p.suffix.lower() not in media.PHOTOS for p in paths):
        raise ValueError('Expected local still images')
    if research is True and (len(paths) < 2 or same_session is not True or framing not in sets.KINDS):
        raise ValueError('Expected a declared framing and same-session set')
    out = dict(protocol='v8-joint-1', field_validated=False, inputs=[])
    if research is True:
        try:
            models = load()
        except (ValueError, TypeError, KeyError, ArithmeticError, OSError, IndexError):
            return dict(out,status='withheld',reasons=['model_not_supported'])
        out.update(framing=framing, reference=models[2]['reference'],
                   warning='Experimental studio comparison. Field accuracy and changes across visits are unknown.')
    if detector is None:
        detector = media.make_pose()
    seen, rows = set(), []
    for i, p in enumerate(paths,1):
        image = media.photo(p)
        key = image.shape, sha256(np.ascontiguousarray(image)).digest()
        if key in seen:
            row = dict(passed_sizes=0,reasons=['duplicate_input'])
        else:
            seen.add(key)
            row = views.measure(image,detector)
        rows.append(row)
        out['inputs'].append(dict(input=i,passed_sizes=row['passed_sizes'],reasons=row['reasons']))
    if research is True:
        out.update(session(rows,models,framing))
    else:
        out['status'] = 'quality_check_only'
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('photos',type=Path,nargs='+')
    parser.add_argument('--research',action='store_true',help='Request experimental studio BIA estimates')
    parser.add_argument('--same-session',action='store_true',help='Confirm one adult, one visit and distinct views')
    parser.add_argument('--framing',choices=sets.KINDS,help='Match portrait crop or full studio frame')
    args = parser.parse_intermixed_args(argv)
    if args.research and (not args.same_session or not args.framing or len(args.photos)<2):
        parser.error('--research requires --same-session, --framing and at least two views')
    cv2.setNumThreads(2)
    try:
        result = analyze(args.photos, research=args.research, same_session=args.same_session,
                         framing=args.framing)
        print(json.dumps(result,indent=2,allow_nan=False))
        return 2 if result.get('reasons')==['model_not_supported'] else 0
    except (ValueError, OSError, RuntimeError, cv2.error, Image.DecompressionBombError):
        print(json.dumps(dict(status='withheld',reasons=['invalid_local_input_or_detector'])))
        return 2


if __name__ == '__main__':
    sys.exit(main())
