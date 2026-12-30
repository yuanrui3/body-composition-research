"""Local, experimental multi-photo comparison. No saved images or personal scores."""
import argparse
import json
from pathlib import Path
import re

import cv2
import numpy as np
import regions
import model20 as model
import compare as previous


def opinions(path):
    payload=json.loads(path.read_text())
    if set(payload)!={'schema','counts'} or payload['schema']!='v20-opinions-1':
        raise ValueError('Expected v20 opinions')
    counts=payload['counts']
    if not isinstance(counts,dict):
        raise ValueError('Expected aggregate counts')
    for key,n in counts.items():
        if (not re.fullmatch(r'\d{1,2}-\d{1,3}/(low|right|high)',key)
            or model.band(int(key.split('-')[0]))!=key.split('/')[0]
            or type(n) is not int or not 0<=n<=10**6):
            raise ValueError('Invalid vote entry')
    return counts


def run(paths,counts=None):
    if not 1<=len(paths)<=4:
        raise ValueError('Supply one to four distinct images')
    cv2.setNumThreads(1)
    w=model.load()
    pose=regions.stable.media.make_pose()
    net=cv2.dnn.readNetFromONNX(str(regions.rgb18.NET))
    bag=[]
    for _,image in previous.images(paths):
        z=regions.measure(image,pose,net)
        if z is not None and np.isfinite(z).all(): bag.append(z)
    p,status=model.compare(w,bag)
    result=dict(field_validated=False,usable_views=len(bag),status=status,experimental_bia_pct=p)
    if counts is not None and p is not None:
        adj=model.adjust(p,counts)
        result['opinion_adjusted_pct']=adj if w['bounds'][0]<=adj<=w['bounds'][1] else None
    return result


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--same-session',required=True,action='store_true',
                     help='Distinct photos of one consenting adult at one visit')
    cli.add_argument('--opinions',type=Path)
    cli.add_argument('photos',type=Path,nargs='+')
    args=cli.parse_args()
    try:
        print(json.dumps(run(args.photos,opinions(args.opinions) if args.opinions else None),indent=2))
    except (ValueError,TypeError,OSError,cv2.error) as exc:
        cli.error(str(exc))
