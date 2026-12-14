"""Label-free measurements of the visible torso outline, including clothing.

All edge searches take place normal to the shoulder-midpoint to hip-midpoint
axis. Landmarks narrow the search. They never supply an absent boundary.
"""
from collections import Counter

import cv2
import numpy as np

from media import MID, UNIT

# Six equal bands. No extrapolation below the visible upper hip.
ROWS = np.arange(62, 170)
MIN_VIEWS = 4
FAILURES = {
    'multiple_people': 'Separate person detections make subject selection ambiguous.',
    'no_pose': 'No confident body pose.',
    'invalid_pose': 'Invalid pose or segmentation output.',
    'torso_too_small': 'Too few shoulder-to-hip pixels.',
    'low_pose_confidence': 'Uncertain shoulders, hips or person detection.',
    'not_frontal': 'Shoulders or hips are turned, foreshortened or facing away.',
    'lean_or_twist': 'Excessive lean, shoulder tilt or shoulder to hip twist.',
    'arm_crossing': 'An elbow, forearm or wrist crosses the measurement area.',
    'raised_arm': 'Raised or strongly bent arms change the torso outline.',
    'arms_asymmetric': 'Uneven arm positions obscure or distort a side boundary.',
    'arm_hidden': 'A required elbow or wrist is poorly visible.',
    'cropped_torso': 'The image cuts through a required shoulder or hip region.',
    'mask_gap': 'The person mask lacks continuous support through the torso.',
    'exposure': 'Extreme clipping or low scene contrast.',
    'blur': 'Insufficient edge detail at the analysis scale.',
    'unresolved_boundary': 'Cannot separate both torso edges from arms or background in every band.',
    'unstable_outline': 'Sudden width changes, imbalance or implausible boundary positions.',
    'too_few_views': 'Need at least four usable frontal views at two samples per second.',
    'inconsistent_views': 'Too few mutually consistent torso profiles or excessive changes in scale.',
}


def _quality(obs):
    rgb, mask = obs['rgb'], obs['mask']
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)[35:172, 24:-24]
    lo, hi = np.percentile(gray, [2, 98])
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    focus = float(lap.var())
    clipped = float(np.mean((gray < 4) | (gray > 251)))
    k = obs['joints']
    span, slope = k[11, :2] - k[12, :2]
    hip, tilt = k[23, :2] - k[24, :2]
    visible = k[[11, 12, 23, 24], 2:].min()
    arms = k[13:17, 2:].min()
    metrics = dict(detector=obs['det'], pose=obs['conf'], torso_px=obs['length'],
                   shoulder_span=span, hip_span=hip, anchor_visibility=visible,
                   arm_visibility=arms, shoulder_tilt=abs(slope), upright=obs['upright'],
                   luma_range=hi-lo, clipped_fraction=clipped, laplacian_variance=focus)
    issues, warnings = [], []
    if min(obs['det'], obs['conf'], visible) < .72:
        issues.append('low_pose_confidence')
    if obs['length'] < 80:
        issues.append('torso_too_small')
    if hi < 32 or lo > 225 or hi-lo < 24 or clipped > .78:
        issues.append('exposure')
    elif clipped > .10:
        warnings.append('partial_clipping')
    if focus < 4:
        issues.append('blur')
    elif focus < 15:
        warnings.append('limited_detail')
    if not (.535 <= span <= 1.05 and .285 <= hip <= .72 and 1.23 <= span/hip <= 2.5):
        issues.append('not_frontal')
    if obs['upright'] < .95 or abs(slope) > .15 or abs(tilt) > .105 or abs(slope-tilt) > .16:
        issues.append('lean_or_twist')
    # Include the actual shoulder span at y=0 and the hip anchors. The
    # analysis grid begins at the shoulder midpoint, so a shoulder just
    # above that line is checked at the nearest available grid row.
    anchor_x = np.rint(MID + k[[11, 12, 23, 24], 0]*UNIT).astype(int)
    anchor_y = np.rint(k[[11, 12, 23, 24], 1]*UNIT).astype(int).clip(0)
    if (min(anchor_x) < 0 or max(anchor_x) >= mask.shape[1] or max(anchor_y) >= mask.shape[0]
            or np.any(mask[anchor_y, anchor_x] < 0)
            or np.any(mask[0, min(anchor_x):max(anchor_x)+1] < 0)
            or np.any(mask[ROWS, MID-20:MID+21] < 0)):
        issues.append('cropped_torso')
    if np.mean(mask[ROWS, MID-14:MID+15] >= 155) < .97:
        issues.append('mask_gap')
    if min(k[13:17, 1]) < .25:
        issues.append('raised_arm')
    if span > .35:
        if arms < .55:
            issues.append('arm_hidden')
        for side, sign in ((0, 1), (1, -1)):
            arm = k[[11+side, 13+side, 15+side], :2]
            path = np.vstack([np.linspace(a, b, 17) for a, b in zip(arm, arm[1:])])
            in_band = (path[:, 1] >= .28) & (path[:, 1] <= 1.07)
            if np.any(in_band & (sign*path[:, 0] < max(.22, .355*span))):
                issues.append('arm_crossing')
                break
        if abs(k[13, 0] + k[14, 0]) > .34*span:
            issues.append('arms_asymmetric')
    return metrics, issues, warnings


def _edge(obs, sign, smooth):
    """From the midline out, look for a mask exit or a visible seam inside an arm.

    A connected arm is not trimmed at a guessed radius. The shoulder, elbow,
    wrist polyline bounds the search for an observed RGB transition. Without
    a clear transition, leave the row unmeasured.
    """
    k = obs['joints']
    side = int(sign < 0)
    span = k[11, 0] - k[12, 0]
    arm = k[[11+side, 13+side, 15+side], :2]
    y = ROWS / UNIT
    arm_x = np.full(len(y), np.inf)
    for a, b in zip(arm, arm[1:]):
        if b[1] < a[1]:
            a, b = b, a
        covers = (y >= a[1]-.02) & (y <= b[1]+.045)
        x = sign * np.interp(y, [a[1], b[1]], [a[0], b[0]]) * UNIT
        arm_x[covers] = np.minimum(arm_x[covers], x[covers])

    cols = MID + sign * np.arange(MID)
    probs = obs['mask'][ROWS[:, None], cols]
    # A cut frame is not evidence that the body ends at the cut.
    end = np.where((probs < 128).any(1), (probs < 128).argmax(1), MID-1)
    clipped = probs[np.arange(len(y)), end] < 0
    # Require the measured edge to lie inside the projected arm centerline.
    joined = end >= arm_x - .035 * UNIT
    pix = smooth[ROWS[:, None], cols]
    radius = np.arange(3, MID-3)[None, :]
    contrast = np.sqrt(np.mean((pix[:, 6:] - pix[:, :-6])**2, axis=2))
    # Reinforce transitions that persist vertically for neighboring rows.
    strength = cv2.blur(contrast, (1, 5))
    delta = end[:, None] - radius
    near_arm = arm_x[:, None] - radius
    isolated = (np.abs(delta) <= 6) & (near_arm >= .018*UNIT)
    interior = (near_arm >= .033*UNIT) & (near_arm <= .19*UNIT) & (delta >= 3)
    possible = np.where(joined[:, None], interior, isolated)
    possible &= (radius >= .145*UNIT) & (radius <= min(.58, .76*span)*UNIT)
    possible &= probs[:, :-6] >= 128
    # Prefer the first of comparable edges when a sliver of background
    # separates the shirt from a limb inside a connected person mask.
    distance = np.where(joined[:, None], abs(near_arm - .105*UNIT), 0)
    scores = np.where(possible, np.minimum(strength, 110) - .33*radius - .8*distance, -np.inf)
    index = scores.argmax(1)
    # Localize the chosen seam at its full contrast peak. Capping alone
    # can displace the measurement inward on a sharp, high-contrast edge.
    local_peak = possible & (abs(radius - (index[:, None] + 3)) <= 3)
    index = np.where(local_peak, strength, -np.inf).argmax(1)
    peaks = strength[np.arange(len(y)), index]
    valid = np.isfinite(scores.max(1)) & (peaks >= np.where(joined, 22, 12)) & ~clipped
    edge = index + 3
    local = np.median(np.lib.stride_tricks.sliding_window_view(
        np.pad(edge, 3, mode='edge'), 7), axis=1)
    valid &= abs(edge - local) <= 6
    return edge, valid, joined, peaks, clipped


def segment(obs):
    """Aligned boolean torso mask over measured rows only, plus boundary evidence."""
    smooth = cv2.GaussianBlur(obs['rgb'].astype(np.float32), (5, 5), 1.)
    l, good_l, arm_l, a, cut_l = _edge(obs, -1, smooth)
    r, good_r, arm_r, b, cut_r = _edge(obs, 1, smooth)
    valid = good_l & good_r
    torso = np.zeros_like(obs['mask'], bool)
    x = np.arange(torso.shape[1]) - MID
    torso[ROWS] = (valid[:, None] & (x >= -l[:, None]) & (x < r[:, None])
                   & (obs['mask'][ROWS] >= 128))
    return torso, l, r, valid, arm_l | arm_r, np.minimum(a, b), cut_l | cut_r


def assess(obs):
    """One independent view. No participant labels, filenames or other views."""
    if 'error' in obs:
        return dict(accepted=False, reasons=[obs['error']], warnings=[], metrics={})
    metrics, issues, warnings = _quality(obs)
    result = dict(accepted=False, reasons=issues, warnings=warnings, metrics=metrics)
    if not issues:
        _, l, r, valid, split, strength, cut = segment(obs)
        bands = np.split(np.arange(len(ROWS)), 6)
        counts = [int(valid[band].sum()) for band in bands]
        metrics.update(edge_coverage=valid.mean(), min_rows_per_band=min(counts),
                       separated_rows=(split & valid).sum())
        if cut.mean() > .05:
            issues.append('cropped_torso')
        if valid.mean() < .68 or min(counts) < 7:
            issues.append('unresolved_boundary')
        if not issues:
            selected = [band[valid[band]] for band in bands]
            span = metrics['shoulder_span'] * UNIT
            profile = np.array([np.median((l+r)[ix]) / span for ix in selected])
            imbalance = np.median(abs(l[valid]-r[valid])/(l[valid]+r[valid]))
            jump = abs(np.diff(profile)).max()
            side_step = max(abs(np.diff([np.median(x[ix]) for ix in selected])).max()
                            for x in (l, r)) / span
            edge = np.median(strength[valid])
            metrics.update(imbalance=imbalance, largest_step=jump, side_step=side_step, edge_strength=edge)
            if profile.min() < .44 or profile.max() > 1.42 or imbalance > .205 or jump > .21 or side_step > .16:
                issues.append('unstable_outline')
            else:
                # Technical ranking only, not a probability of correctness.
                score = (.38 * valid.mean() + .16 * min(edge / 80, 1)
                         + .16 * metrics['arm_visibility'] + .15 * max(0, 1-4*imbalance)
                         + .15 * max(0, 1-5*metrics['shoulder_tilt']))
                result.update(accepted=True, widths=profile.tolist(), quality=round(float(score), 5))
    result['metrics'] = {k: round(float(v), 5) for k, v in metrics.items()}
    return result


def pool(views):
    """Select one independent photo and a robust, temporally supported video profile."""
    good = [(i, v) for i, v in enumerate(views) if v['accepted']]
    rejected = Counter(code for v in views for code in v['reasons'])
    qc = dict(sampled=len(views), usable=len(good), retained=0,
              frame_rejections=dict(rejected),
              frame_warnings=dict(Counter(code for v in views for code in v['warnings'])),
              reasons=[])
    if rejected['multiple_people']:
        qc['reasons'].append('multiple_people')
        return {}, qc
    out = {}
    if good:
        idx, best = max(good, key=lambda pair: pair[1]['quality'])
        out['photo'] = best['widths']
        qc['best_frame'] = idx
        qc['best_quality'] = best['quality']
    if len(good) < MIN_VIEWS:
        qc['reasons'].append('too_few_views')
        return out, qc
    widths = np.array([v['widths'] for _, v in good])
    lengths = np.array([v['metrics']['torso_px'] for _, v in good])
    error = abs(widths - np.median(widths, axis=0))
    keep = ((np.median(error, axis=1) <= .075) & (error.max(1) <= .165)
            & (abs(lengths/np.median(lengths)-1) <= .17))
    qc['retained'] = int(keep.sum())
    if keep.sum() < MIN_VIEWS or keep.mean() < .60:
        qc['reasons'].append('inconsistent_views')
        return out, qc
    out['video'] = np.median(widths[keep], axis=0).tolist()
    return out, qc
