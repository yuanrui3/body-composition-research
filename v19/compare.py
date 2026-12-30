"""On-device comparison for distinct stills of one adult in one session."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

import stable


def images(paths):
    seen = set()
    for path in paths:
        with Image.open(path) as source:
            if getattr(source,'n_frames',1) != 1:
                raise ValueError('Single-frame photos only')
            original = ImageOps.exif_transpose(source).convert('RGB')
        # Find exact letterboxing before thumbnail resampling. Keep v18 original.
        box = stable.content_box(np.asarray(original))
        normalized = original.crop(box) if box else original.copy()
        for image in (normalized,original):
            image.thumbnail((stable.media.MAX_EDGE,)*2)
        key = normalized.size, hashlib.sha256(normalized.tobytes()).digest()
        if key in seen:
            raise ValueError('Repeated photo or identical content inside margins')
        seen.add(key)
        yield np.asarray(original),np.asarray(normalized)


def run(paths):
    if not 1 <= len(paths) <= 4:
        raise ValueError('Supply one to four distinct photos')
    cv2.setNumThreads(1)
    w = stable.rgb18.load()
    pose = stable.media.make_pose()
    net = cv2.dnn.readNetFromONNX(str(stable.rgb18.NET))
    frames = [[],[]]
    diagnostics = []
    for pair in images(paths):
        row = {}
        for j,img in enumerate(pair):
            e,reason,n = stable.feature(img,pose,net,stable=bool(j))
            row[f'v{18+j}'] = dict(status=reason,pose_count=n)
            frames[j].append(e)
        diagnostics.append(row)
    result = dict(photos=diagnostics,field_validated=False)
    for j,bag in enumerate(frames):
        value,status = stable.compare(w,bag)
        result[f'v{18+j}'] = dict(status=status,experimental_bia_pct=value,
                                   usable_views=sum(e is not None for e in bag))
    return result


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--same-session',action='store_true',required=True,
                     help='Distinct views of one consenting adult in one visit')
    cli.add_argument('photos',type=Path,nargs='+')
    args = cli.parse_args()
    try:
        print(json.dumps(run(args.photos),indent=2,allow_nan=False))
    except (ValueError,OSError,cv2.error) as error:
        cli.error(str(error))
