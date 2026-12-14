"""Private v9 same-visit research comparisons. Default output is geometry only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import regions
import bands
import compare
import fusion
import hybrid
import media
import sets

HERE = Path(__file__).resolve().parent
OUT = HERE/'results'


def load(directory=OUT):
    path = directory/'region_weights.json'
    fit = json.loads(path.read_text())
    report = json.loads((directory/'study.json').read_text())
    if (fit['schema']!='v9-region-1' or report['schema']!='v9-studio-1'
            or report['weights_sha256']!=hybrid.digest(path)
            or fit['v8_sha256']!=hybrid.digest(compare.RESULTS/'joint_weights.json')
            or fit['field_validated'] is not False or report['field_validated'] is not False
            or fit['research_only'] is not True or fit['penalty']!=bands.PENALTY
            or type(fit['n']) is not int or not fusion.MIN_N<=fit['n']<=report['n']
            or report['reference']!='Tanita MC-980 BIA'):
        raise ValueError('Incompatible v9 fit')
    coef = np.array(fit['coef'])
    if coef.shape!=(6,) or coef.dtype.kind not in 'fi' or not np.isfinite(coef).all():
        raise ValueError('Invalid update weights')
    return compare.load(),fit,report


def evidence_ok(report,framing):
    """Minimum support for research display, not a claim of improvement over v8."""
    for panel in ('all','supplemented'):
        stats = report[framing]['session'][panel]
        if stats['n']<fusion.MIN_N or not -100<stats['vs_mean']['learned']['ci95'][1]<0:
            return False
    return True


def session(rows,framing,*,models=None,aggregate_evaluation=False):
    """Compute a masked candidate internally for blinded aggregate validation.

    Individual use also requires adequate paired support among contributors.
    """
    if framing not in sets.KINDS:
        raise ValueError('Unknown framing')
    output = dict(baseline=None,candidate=None,reason='',added_views=0,anchors=[],partial_views=[])
    for reason in ('duplicate_input','multiple_people'):
        if any(reason in row['reasons'] for row in rows):
            return dict(output,reason=reason)
    (old,anatomy,previous),fit,evidence = load() if models is None else models
    selected,estimates = [],[]
    for j,row in enumerate(rows,1):
        _, pair = compare.v7.scores(dict(row,recovered=False,retry=None),old)
        if pair is not None:
            selected.append(row)
            estimates.append(pair[1])
            output['anchors'].append(j)
        elif row['portrait'] is None and len(bands.trim(bands.collect([row]),old[1])):
            output['partial_views'].append(j)
    if len(selected)<2:
        return dict(output,reason='need_two_supported_portraits')
    def features(key):
        return np.stack([r[key] for r in selected])
    contour = features('contour')
    x = np.c_[hybrid.design(features('portrait'),contour,old[2]), compare.bodym.encode(anatomy,contour)]
    extra = bands.trim(bands.collect(rows),old[1])
    result = bands.joint(x,features('technical'),features('pose'),np.asarray(estimates),
                         extra,previous['joint'],previous['correction'][framing]['joint'],fit)
    if result is None:
        return dict(output,reason='outside_v8_support')
    output.update(baseline=result['baseline'],candidate=result['learned'],added_views=result['used'])
    if not result['used']:
        output['reason'] = 'outside_fusion_support' if result['reverted'] else 'no_supplement'
    if not aggregate_evaluation and not evidence_ok(evidence,framing):
        output.update(candidate=None,reason='insufficient_validation')
    return output


def analyze(paths,*,research=False,same_session=False,framing=None,detector=None):
    paths = list(map(Path,paths))
    if (not paths or any(not p.is_file() or p.suffix.lower() not in media.PHOTOS for p in paths)
            or (research is True and (same_session is not True or framing not in sets.KINDS
                                     or len(paths)<2))):
        raise ValueError('Invalid local study request')
    out = dict(protocol='v9-region-1',field_validated=False,status='geometry_only',inputs=[])
    seen,rows = set(),[]
    if detector is None:
        detector = media.make_pose()
    for i,p in enumerate(paths,1):
        image = media.photo(p)
        keys = {(image.shape,sha256(view.tobytes()).digest()) for view in (image,image[:,::-1])}
        if keys & seen:
            return dict(out,status='withheld',reason='duplicate_input')
        seen.update(keys)
        r = regions.measure(image,detector)
        rows.append(r)
        out['inputs'].append(dict(input=i,complete=r['contour'] is not None,
                                  reasons=r['reasons'],partial_bands=[j for j,v in enumerate(
                                      r['partial'],1) if v is not None]))
    if research is True:
        try:
            result = session(rows,framing)
        except (ValueError,TypeError,KeyError,ArithmeticError,IndexError,OSError):
            return dict(out,status='withheld',reason='model_not_supported')
        old,new = result.pop('baseline'),result.pop('candidate')
        out.update(result,status='research_only' if old is not None else 'withheld',framing=framing,
                   reference='Tanita MC-980 BIA',warning='Studio research only. Field accuracy is unknown.',
                   v8_calibrated_pct=None if old is None else round(old,2),
                   v9_pct=None if new is None else round(new,2))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('photos',type=Path,nargs='+')
    p.add_argument('--research',action='store_true')
    p.add_argument('--same-session',action='store_true',help='Confirm distinct views of one adult at one visit')
    p.add_argument('--framing',choices=sets.KINDS)
    a = p.parse_intermixed_args(argv)
    if a.research and (not a.same_session or not a.framing or len(a.photos)<2):
        p.error('Numerical research requires --same-session, --framing and two or more photos')
    cv2.setNumThreads(2)
    try:
        result = analyze(a.photos,research=a.research,same_session=a.same_session,framing=a.framing)
        print(json.dumps(result,indent=2,allow_nan=False))
        return 2 if result.get('reason')=='model_not_supported' else 0
    except (ValueError,OSError,RuntimeError,cv2.error,Image.DecompressionBombError):
        print(json.dumps(dict(status='withheld',reason='invalid_local_input_or_detector')))
        return 2


if __name__=='__main__':
    raise SystemExit(main())
