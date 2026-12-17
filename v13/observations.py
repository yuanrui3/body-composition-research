"""Local acquisition of torso sections and 3D pose directions. No pixels in the cache."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from v12 import anchor, acquire12
from v12.acquire12 import capture, media, anatomy, profile_extract
import lower

ROOT = Path(__file__).resolve().parents[1]
LEVELS = np.arange(4,13)/10
AXES = [11,12,23,24]


def axes(pose):
    # Pose.infer leaves this image's oriented 256-square crop in the DNN.
    # Image and world outputs share the same roll. Keeping both in that
    # coordinate system avoids applying the ROI rotation twice.
    xy, xyz = pose.model.forward(['Identity','Identity_4'])
    xy = xy.reshape(-1,5)[AXES,:2].astype(float)
    xyz = xyz.reshape(-1,3)[AXES].astype(float)
    return xy, xyz


def sections(obs):
    """Measure the central run. Preserve a raw control and flag limb contact."""
    k,mask = obs['joints'], obs['extended_mask']
    mid,u = media.MID, media.UNIT
    rows = np.rint(LEVELS[:,None]*u).astype(int) + np.arange(-6,7)
    lines = mask[rows]
    def boundary(sign):
        a = lines[:,:,mid+sign*np.arange(mid)]
        edges = (a<128).argmax(2)
        valid = (edges > .065*u) & (edges < mid-3)
        valid &= np.take_along_axis(a,edges[:,:,None],axis=2)[:,:,0] >= 0
        return edges,valid
    l,okl = boundary(-1)
    r,okr = boundary(1)
    valid = okl & okr & (np.abs(l-r) < .43*u)
    widths = (l+r-1)/u
    # Flag a projected upper arm, forearm or hand close to either visible boundary.
    contact = np.zeros_like(valid)
    for j in (0,1):
        for first,last in [(11,13),(13,15),(15,19)]:
            a,b = k[[first+j,last+j],:2]
            if b[1]<a[1]:
                a,b=b,a
            h = rows/u
            on = (h>=a[1]-.045)&(h<=b[1]+.045)
            x = np.interp(h,[a[1],b[1]],[a[0],b[0]])
            contact |= on & (np.minimum(abs(x+l/u),abs(x-r/u)) < .13)
    # Only the validated front segmentation may replace a joined outer edge.
    split = anatomy.assess(obs)
    seam = np.zeros_like(valid)
    corrected = widths.copy()
    if split['accepted']:
        _,left,right,both,*_ = anatomy.segment(obs)
        index = rows-anatomy.ROWS[0]
        present = (index>=0)&(index<len(left))
        index = index.clip(0,len(left)-1)
        seam = present & both[index]
        corrected[seam] = ((left+right)[index]/u)[seam]
    metric_hip = lower.single(obs)['hip']
    result = []
    for j,level in enumerate(LEVELS):
        keep = valid[j]
        if keep.sum()<7:
            result.append(None)
            continue
        orig = float(np.median(widths[j,keep]))
        clean = keep & (seam[j] | ~contact[j])
        resolved = clean.sum()>=6
        w = float(np.median(corrected[j,clean])) if resolved else orig
        if level==1.2 and metric_hip is not None and not resolved:
            w = float(metric_hip)
            resolved = True
        result.append([w,orig,bool(resolved)])
    return result


def inspect(rgb, pose):
    detection = pose.infer(rgb)
    if pose.det.ambiguous:
        raise ValueError('Multiple people')
    frozen=SimpleNamespace(infer=lambda _:detection,det=pose.det)
    obs = capture.observe(rgb,frozen)
    if 'error' in obs:
        return {'reason':obs['error']},obs
    k=obs['joints']
    if min(obs['det'],obs['conf'],k[AXES,2:].min())<.72 or obs['upright']<.95 or obs['length']<80:
        return {'reason':'pose_support'},obs
    xy, xyz = axes(pose)
    if not np.isfinite(xyz).all() or not np.isfinite(xy).all():
        return {'reason':'invalid_axes'},obs
    kind, profile = profile_extract.measure(rgb,frozen)
    return dict(xy=xy, xyz=xyz, sections=sections(obs), view=kind, profile=profile),obs


def record(item):
    pose=capture.field_study.detector()
    seen,frames,strong=set(),[],[]
    for rgb in media.frames(item[1]):
        if rgb.shape!=(540,960,3):
            raise ValueError('Unexpected studio resolution')
        curr={}
        strong.append(curr)
        key=sha256(rgb).digest()
        if key in seen:
            frames.append(dict(reason='duplicate'))
            continue
        seen.add(key)
        frame, native=inspect(rgb,pose)
        frames.append(frame)
        # Preserve the original v10 fit, including its training-only crop augmentation.
        for role,image in [('full',rgb),('crop',rgb[84:404,360:600])]:
            obs=native if role=='full' else capture.observe(image,pose)
            if obs.get('error')=='multiple_people':
                raise ValueError('Ambiguous recording')
            if 'error' in obs or obs['joints'][11,0]-obs['joints'][12,0]<=.265:
                break
            curr[role]=capture.measure(image,pose,obs)
    return dict(frames=frames,strong=strong)


def validate(data):
    frames=[f for r in data for f in r['frames']]
    if (len(data)!=106 or len(frames)!=3476 or any(len(r['frames'])!=len(r['strong']) for r in data)
            or sum(f.get('view')=='side' for f in frames)!=754
            or sum(f.get('view')=='front' for f in frames)!=1201):
        raise ValueError('Changed cohort, orientation or sampling')


def collect(source,jobs):
    if not 1<=jobs<=8:
        raise ValueError('Choose 1 to 8 workers')
    result=capture.dataset(source,jobs,worker=record)
    validate(result)
    return result


if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--cache',type=Path,required=True)
    a=p.parse_args()
    file=a.cache.resolve()
    if file.parent!=ROOT/'rerun_v13' or file.exists():
        p.error('Select a new private file in rerun_v13/')
    file.parent.mkdir(mode=0o700,exist_ok=True)
    measurements=collect(a.source,a.jobs)
    text=json.dumps(measurements,default=acquire12.scalar,allow_nan=False)
    with file.open('x') as out:
        out.write(text)
    print('Verified v12 view counts and studio dimensions')
