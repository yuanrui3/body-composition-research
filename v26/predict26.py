"""Label-free comparisons for one consenting adult, one visit, distinct views."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import model26 as m
from parse26 import Parser,detect,part,R,cv2
from visibility import REGIONS,assess
import predict25 as previous


def load():
    parent,stable=m.prev.load()
    baseline,primary=m.load()
    extended,outline=m.load(m.PRIVATE/'outline_model.npz')
    if not m.prev.fingerprint(baseline)==m.prev.fingerprint(extended)==m.prev.fingerprint(parent):
        raise ValueError('Mismatched base models')
    return parent,stable,primary,outline


def one(img,parser):
    pose,net=part.engines()
    rgb,det=detect(img,pose)
    if det is None:return None
    features=R.describe(rgb,det,net)
    if features is None or not np.isfinite(features[0]).all():return None
    frame=parser(rgb,det)
    masks=[]
    notes=[]
    for rule in (False,True):
        keep,reasons,metrics=assess(frame,rule)
        for j in np.flatnonzero(~np.isfinite(features).all(1)):
            keep[j]=False
            reasons[j].append('missing_embedding')
        masks.append(keep)
        notes.append({REGIONS[j]:r for j,r in enumerate(reasons) if r})
    return features,np.array(masks),notes,frame


def run(models,images):
    parent,stable,primary,outline=models
    cv2.setNumThreads(1)
    views,flags,diagnostics,seen=[],[],[],set()
    with Parser() as parser:
        for i,img in enumerate(images):
            if i>=4:raise ValueError('At most four views')
            digest=hashlib.sha256(img.tobytes()).digest()
            if digest in seen:raise ValueError('Duplicate image')
            seen.add(digest)
            result=one(img,parser)
            if result is None:
                diagnostics.append(dict(status='pose_or_crop'))
                continue
            z,mask,notes,_=result
            views.append(z)
            flags.append(mask)
            diagnostics.append(dict(excluded=notes[0],outline_excluded=notes[1]))
    out=dict(field_validated=False,views=diagnostics)
    # Baselines require complete regions. Never present missing embeddings as real.
    complete=[z for z in views if np.isfinite(z).all()]
    out['v24']=m.m.decision(parent,complete)
    out['v25']=m.prev.decision(parent,stable,complete)
    for i,(key,h) in enumerate([('v26',primary),('outline',outline)]):
        out[key]=m.decision(parent,h,views,[r[i] for r in flags])
    return out


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--same-session',required=True,action='store_true')
    cli.add_argument('photos',type=Path,nargs='+')
    args=cli.parse_args()
    if not 2<=len(args.photos)<=4:
        cli.error('Supply two to four distinct photos')
    try:
        images=previous.old.p.predict22.predict20.previous.images(args.photos)
        print(json.dumps(run(load(),(img for _,img in images)),allow_nan=False,indent=2))
    except (ValueError,OSError,RuntimeError) as exc:
        cli.error(str(exc))
