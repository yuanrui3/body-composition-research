"""Experimental camera correction for visible sections of a turning torso."""
import json
from pathlib import Path

import cv2
import numpy as np

import anatomy
import media

WEIGHTS = Path(__file__).with_name('weights.json')
SCHEMA = 'oblique-1'
AXES = [11,12,23,24]
LEVELS = anatomy.ROWS.reshape(6,-1).mean(axis=1)/media.UNIT
# Fixed, approximate ellipse priors. No individual depth is observed.
DEPTH = np.interp(LEVELS,[.65,1.05],[.75,.65])


def unit(v):
    length = np.linalg.norm(v)
    if length < 1e-6 or not np.isfinite(length):
        raise ValueError('Degenerate pose')
    return v/length


def correction(xy, xyz):
    """Adapt v13's projected lateral axes to the six v6 measurement bands."""
    vertical = unit(xy[2:].mean(0)-xy[:2].mean(0))
    spine = unit(xyz[2:].mean(0)-xyz[:2].mean(0))
    t = np.linalg.norm(spine[:2])
    if t < .87 or unit(spine[:2]) @ vertical < .96:
        raise ValueError('Excessive forward bend')
    h = np.array([vertical[1],-vertical[0],0])
    def lateral(v):
        return unit(v-spine*(spine @ v))
    a,b = lateral(xyz[0]-xyz[1]), lateral(xyz[2]-xyz[3])
    if a @ b < .70:
        raise ValueError('Excessive twist')
    u = np.array([unit(a*(1-z)+b*z) for z in LEVELS.clip(0,1)])
    c2 = np.clip((u @ h)**2,0,1)
    factor = t/np.sqrt(c2+(1-c2)*DEPTH**2)
    factor[c2 < .36] = np.nan
    return factor


def capture_axes(pose):
    # Read immediately after inference, before the next scale changes the ROI.
    a,b = pose.model.forward(['Identity','Identity_4'])
    return a.reshape(-1,5)[AXES,:2].astype(float), b.reshape(-1,3)[AXES].astype(float)


def visible(obs):
    """Use isolated silhouette exits or separately resolved bilateral RGB seams. Never mirror a missing edge."""
    k = obs['joints']
    _,issues,_ = anatomy._quality(obs)
    if set(issues) & {'blur','exposure','low_pose_confidence','torso_too_small','mask_gap','cropped_torso'}:
        return None
    if obs['upright'] < .86 or abs(k[23,1]-k[24,1]) > .20 or abs(k[11,1]-k[12,1]) > .27:
        return None
    rows,mid,u = anatomy.ROWS,media.MID,media.UNIT
    smooth = cv2.GaussianBlur(obs['rgb'].astype(np.float32),(5,5),1.)
    ok = np.ones(len(rows),bool)
    sides = []
    for sign in (-1,1):
        cols = mid+sign*np.arange(mid)
        mask = obs['mask'][rows[:,None],cols]
        end = (mask<128).argmax(1)
        ix = np.arange(len(rows))
        ok &= (end>.10*u)&(end<.60*u)&(mask[ix,(end+6).clip(max=mid-1)]>=0)
        pix = smooth[rows[:,None],cols]
        contrast = cv2.blur(np.sqrt(np.mean((pix[:,6:]-pix[:,:-6])**2,axis=2)),(1,5))
        radius = np.arange(3,mid-3)
        scores = np.where(abs(radius-end[:,None])<=5,contrast,-1)
        peak = scores.argmax(1)+3
        ok &= scores.max(1)>=12
        sides.append(peak)
    left,right = sides
    # An arm can cross the middle without obscuring the outside edge. Reject
    # rows close to either limb at either boundary, including crossed hands.
    y = rows/u
    for j in (0,1):
        for first,last in ((11,13),(13,15),(15,19)):
            a,b = k[[first+j,last+j],:2]
            p = np.linspace(a,b,36)
            near = abs(y[:,None]-p[:,1]) < .055
            distance = np.minimum(abs(-left[:,None]/u-p[:,0]),abs(right[:,None]/u-p[:,0]))
            ok &= ~np.any(near & (distance < .12),axis=1)
    # Use v6's RGB seam search when a limb touches the silhouette. It
    # assumes conventional left/right ordering, so restrict this path to
    # front-facing landmarks with visible elbows and wrists, no crossed arms.
    span = k[11,0]-k[12,0]
    if span>=.535 and k[23,0]>k[24,0] and k[13:17,2:].min()>=.55:
        _,l,r,valid,_,_,cut = anatomy.segment(obs)
        seam = valid & ~cut
        for j,sign,edge in ((0,1,r),(1,-1,l)):
            path = np.vstack([np.linspace(k[a+j,:2],k[b+j,:2],48)
                              for a,b in ((11,13),(13,15),(15,19))])
            overlap = abs(y[:,None]-path[:,1]) < .04
            seam &= ~(overlap & (sign*path[:,0]<edge[:,None]/u+.025)).any(1)
        left = np.where(seam,l,left)
        right = np.where(seam,r,right)
        ok |= seam
    widths = (left+right)/u
    ok &= (abs(left-right)/(left+right)<.30)
    out = np.full(6,np.nan)
    for i,band in enumerate(np.split(np.arange(len(rows)),6)):
        v = widths[band[ok[band]]]
        if len(v)>=7 and np.ptp(v)<.13:
            out[i] = np.median(v)
    return out


def extract(observations, axes):
    if axes is None or any(o.get('error')=='multiple_people' for o in observations):
        return None
    try:
        factor = correction(*axes)
    except ValueError:
        return None
    if not np.isfinite(factor).any():
        return None
    rows = []
    for obs in observations:
        w = None if 'error' in obs else visible(obs)
        rows.append(np.full(6,np.nan) if w is None else w*factor)
    x = np.array(rows)
    out = np.full(6,np.nan)
    for j,col in enumerate(x.T):
        clean = col[np.isfinite(col)]
        if len(clean)>=3 and np.isfinite(col[0]) and np.ptp(clean)<=.085:
            out[j] = np.median(clean)
    return out if np.isfinite(out).sum()>=2 else None


def pool(rows):
    """Two distinct observations per retained band. Reject inconsistent widths."""
    if len(rows)<2:
        return None
    x = np.array(rows)
    bands, values, used = [],[],set()
    for i,col in enumerate(x.T):
        ids = np.flatnonzero(np.isfinite(col))
        if len(ids)<2:
            continue
        good = ids[abs(col[ids]-np.median(col[ids]))<=.05]
        if len(good)>=2 and len(good)*2>len(ids) and np.ptp(col[good])<=.09:
            bands.append(i)
            values.append(float(np.median(col[good])))
            used.update(good)
    if len(bands)<3:
        return None
    return ''.join(map(str,bands)),np.array(values),len(used)


def load():
    w = json.loads(WEIGHTS.read_text())
    if w['schema']!=SCHEMA or w['field_validated'] is not False or w['n']!=106:
        raise ValueError('Invalid experimental fit')
    return w


def predict(weights, pooled):
    if not pooled:
        return None
    key,x,n = pooled
    m = weights['fits'].get(key)
    if not m or n<2 or x.shape!=(len(key),) or not np.all((x>=m['low']) & (x<=m['high'])):
        return None
    score = float((x-m['center'])/m['scale'] @ m['coef']+weights['mean'])
    lo,hi = weights['bounds']
    return score if lo<=score<=hi else None
