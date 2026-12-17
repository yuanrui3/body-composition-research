"""Screen real front and side photographs from one visit. Offline and research-only."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import study, anchor, acquire12, pairs
from .acquire12 import capture, media, profile_extract
import infer10


def load(directory=study.OUT):
    body = (directory/'weights.json').read_bytes()
    r = json.loads((directory/'study.json').read_text())
    w = json.loads(body)
    if (r['weights_sha256'] != sha256(body).hexdigest() or w['research_only'] is not True
            or not r['v11_side_reproduced'] or not r['v10']['v10_reproduced']
            or any(m['schema'] != study.SCHEMA or m['reference'] != study.REFERENCE
                   or m['field_validated'] is not False for m in (r,w))):
        raise ValueError('Unverified v12 weights')
    for name in ('one_front', 'two_front', 'front_side'):
        m = w['models']['pair'][name]
        arr = np.asarray([m[k] for k in ('low','center','high','scale','coef')],float)
        if (arr.shape != (5, 12 if name == 'front_side' else 6)
                or not np.isfinite(arr).all() or np.any(arr[3] <= 0) or np.any(np.diff(arr[:3],axis=0)<0)
                or not 0 < m['bounds'][0] <= m['intercept'] <= m['bounds'][1] < 100
                or m['draws'] != pairs.DRAWS or m['adults'] != r['random']['untrimmed']['all']['n']):
            raise ValueError('Invalid paired model')
    return w


def seen_before(seen, rgb):
    # Deduplicate exactly decoded images and their horizontal reflections.
    keys = {(rgb.shape,sha256(a.tobytes()).digest()) for a in (rgb,rgb[:,::-1])}
    if keys & seen:
        return True
    seen.update(keys)
    return False


def pair_scores(front, side, weights, second=None):
    model = weights['models']['pair']
    if second is None:
        before, ok1 = pairs.apply(model['one_front'], front)
    else:
        before, ok1 = pairs.apply(model['two_front'], (front+second)/2)
    after, ok2 = pairs.apply(model['front_side'], np.r_[front,side])
    if not (ok1 and ok2):
        return None
    return float(before), float(after)


def analyze(front, side, *, same_session, mode='pair', research=False, studio=False, detector=None):
    if (not same_session or not front or not side or mode not in ('pair','compare','session')
            or (mode=='pair' and (len(front),len(side))!=(1,1))
            or (mode=='compare' and (len(front),len(side))!=(2,1))
            or (mode=='session' and len(front)<2) or (research and not studio)):
        raise ValueError('Confirm one visit and specify the appropriate number of views')
    out = dict(schema=study.SCHEMA, mode=mode, field_validated=False, inputs=[])
    def reject(reason):
        return dict(out,status='withheld',reason=reason)
    pose = media.make_pose() if detector is None else detector
    seen, f, s = set(), [], []
    for name, paths in [('front',front),('side',side)]:
        for path in paths:
            if not path.is_file() or path.suffix.lower() not in media.PHOTOS:
                raise ValueError('Expected local stills')
            rgb = media.photo(path)
            if seen_before(seen, rgb):
                return reject('duplicate_or_reflection')
            if studio and rgb.shape != (540,960,3):
                return reject('different_studio_framing')
            if name=='front' and mode=='session':
                row = capture.measure(rgb, pose)
                if 'multiple_people' in row['reasons']:
                    return reject('multiple_people')
                out['inputs'].append(dict(role=name, complete=row['contour'] is not None,
                                          reasons=row['reasons']))
                f.append(row)
            else:
                view, vector = profile_extract.measure(rgb,pose)
                out['inputs'].append(dict(role=name, detected=view))
                if view != name or vector is None:
                    return reject('view_mismatch_or_unusable')
                (f if name=='front' else s).append(vector)
    w = load()
    if mode in ('pair', 'compare'):
        scores = pair_scores(f[0], s[0], w, second=f[1] if mode=='compare' else None)
        out['front_only_count'] = len(f)
        out['combined_front_input'] = 1
        if scores is None:
            return reject('outside_paired_support')
        before, after = scores
    else:
        _, before, info = infer10.paired(f,'full',infer10.load())
        out['front_session'] = info
        if before is None:
            return reject('unsupported_front_session')
        after, used = anchor.apply(w['v10_correction'],np.median(s,axis=0),before)
        if not used:
            return reject('no_supported_side_correction')
    out.update(status='geometry_only', supported=True,
               caution='Same-recording studio experiment. Accuracy on independent photos is unknown.')
    if research and studio:
        out.update(status='research', target=study.REFERENCE,
                   front_only_pct=round(before,2), front_side_pct=round(after,2))
    return out


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--front',nargs='+',type=Path,required=True)
    p.add_argument('--side',nargs='+',type=Path,required=True)
    p.add_argument('--same-session',action='store_true',required=True,
                   help='Confirm that the photos show one adult at one visit')
    p.add_argument('--mode',choices=['pair','compare','session'],default='pair',
                   help='pair uses one front and one side. compare uses two fronts and one side. '
                        'session applies a side correction to at least two v10 fronts.')
    p.add_argument('--studio',action='store_true',help='Confirm the original full-frame studio protocol')
    p.add_argument('--research',action='store_true',help='Request exploratory scores under --studio')
    args = p.parse_args()
    if args.research and not args.studio:
        p.error('Research estimates require the studio protocol')
    cv2.setNumThreads(1)
    try:
        print(json.dumps(analyze(**vars(args)),indent=2,allow_nan=False))
    except (cv2.error, Image.DecompressionBombError, ArithmeticError, TypeError, ValueError,
            KeyError, IndexError, OSError, RuntimeError):
        print(json.dumps(dict(status='withheld',reason='invalid_input_or_unavailable_model')))
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
