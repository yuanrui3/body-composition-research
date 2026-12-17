"""Analyze one local turn or a same-visit set of real full-body photographs."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import study, shape
from .observations import capture, inspect, media, ROOT
from . import evaluation as ev
from v12.run import seen_before
import infer10


def load(directory=study.OUT):
    raw=(directory/'weights.json').read_bytes()
    artifact=json.loads(raw)
    report=json.loads((directory/'study.json').read_text())
    if (sha256(raw).hexdigest()!=report['weights_sha256']
            or not report['v10_reproduced'] or not report['v12_reproduced']
            or any(m['schema']!=ev.SCHEMA or m['field_validated'] is not False
                   or m['reference']!=study.REFERENCE for m in (artifact,report))
            or artifact['research_only'] is not True or artifact['levels']!=shape.LEVELS.tolist()
            or artifact['features']!=list(shape.FEATURES)):
        raise ValueError('Unverified comparison')
    m=artifact['correction']
    if m is not None and (m['variant']!='canonical' or len(m['coef'])!=len(shape.FEATURES)
                          or m['v10_sha256']!=report['v10_sha256']):
        raise ValueError('Unexpected correction')
    return m


def export(d,filename):
    """Write only a mesh of the fitted trunk, with no pixels or landmarks."""
    path=Path(filename).resolve()
    if path.parent!=ROOT/'rerun_v13' or path.suffix.lower()!='.obj':
        raise ValueError('Choose a private OBJ path')
    vertices,faces=shape.mesh(d)
    path.parent.mkdir(exist_ok=True,mode=0o700)
    content=['# Relative units. Upright clothed torso only.']
    content.extend('v %.7f %.7f %.7f'%(x,-y,-z) for x,y,z in vertices)
    content.extend('f %d %d %d'%tuple(t+1) for t in faces)
    with path.open('x') as stream:
        stream.write('\n'.join(content)+'\n')


def inputs(paths):
    if not paths or any(not p.is_file() for p in paths):
        raise ValueError('Invalid media')
    if len(paths)==1 and paths[0].suffix.lower() in media.VIDEOS:
        yield from media.frames(paths[0])
    elif len(paths)>=3 and all(p.suffix.lower() in media.PHOTOS for p in paths):
        for p in paths:
            yield media.photo(p)
    else:
        raise ValueError('Use one clip or at least three photographs')


def analyze(paths,*,same_session,studio=False,research=False,mesh=None,detector=None):
    if not same_session or (research and not studio):
        raise ValueError('Confirm one session and match the research protocol')
    pose=media.make_pose() if detector is None else detector
    paths=list(map(Path,paths))
    out=dict(schema=ev.SCHEMA,field_validated=False,status='geometry_only')
    views,front,seen,qc=[],[],set(),Counter()
    for rgb in inputs(paths):
        if studio and rgb.shape!=(540,960,3):
            return dict(out,status='withheld',reason='different_studio_framing')
        if seen_before(seen,rgb):
            if len(paths)>1:
                return dict(out,status='withheld',reason='duplicate_or_reflection')
            qc['duplicate']+=1
            continue
        frame,native=inspect(rgb,pose)
        v=shape.view(frame)
        if v is not None:
            views.append(v)
            qc[v.bin]+=1
        else:
            qc['unsupported_pose_or_edges']+=1
        if 'error' not in native and native['joints'][11,0]-native['joints'][12,0]>.265:
            r=capture.measure(rgb,pose,native)
            if 'multiple_people' in r['reasons']:
                return dict(out,status='withheld',reason='multiple_people')
            front.append(r)
    d=shape.reconstruct(views)
    out.update(frames=dict(qc),reconstructed=d is not None)
    _,before,_=infer10.paired(front,'full',infer10.load()) if len(front)>=2 else (None,None,None)
    out['v10_supported']=before is not None
    if before is not None:
        m=load()
        after,used=ev.apply(m,None if d is None else shape.features(d),before)
        out['shape_used']=used
        if not used:
            out['reason']='insufficient_geometry' if d is None else 'unsupported_correction'
        if research and studio:
            out.update(status='research',target=study.REFERENCE,v10_pct=round(before,2),
                       v13_pct=round(after,2),fallback_to_v10=not used)
    else:
        out.update(reason='unsupported_v10_session',shape_used=False)
    if mesh is not None:
        if d is not None:
            export(d,mesh)
        out['mesh_written']=d is not None
    return out


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('paths',nargs='+',type=Path)
    p.add_argument('--same-session',required=True,action='store_true',
                   help='Confirm one adult at one visit')
    p.add_argument('--studio',action='store_true',help='Confirm the original full-frame studio protocol')
    p.add_argument('--research',action='store_true',help='Request exploratory BIA estimates with --studio')
    p.add_argument('--mesh',type=Path,help='Optionally save a new private file under rerun_v13/ ending in .obj')
    a=p.parse_args()
    if a.research and not a.studio:
        p.error('Research scores require the original studio protocol')
    cv2.setNumThreads(1)
    try:
        print(json.dumps(analyze(**vars(a)),indent=2,allow_nan=False))
    except (cv2.error,Image.DecompressionBombError,ArithmeticError,ValueError,TypeError,
            KeyError,IndexError,RuntimeError,OSError):
        print(json.dumps(dict(status='withheld',reason='invalid_input_model_or_output_path')))
        return 2
    return 0


if __name__=='__main__':
    raise SystemExit(main())
