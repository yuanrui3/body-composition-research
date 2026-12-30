"""Local research comparison for distinct photos of the same consenting adult at one visit."""
from pathlib import Path
import argparse,json
import cv2
import numpy as np
from augment import CACHE,R,part
import model21 as m
import predict20


def run(paths,weights):
    if not 1<=len(paths)<=4: raise ValueError('Supply one to four different photos')
    cv2.setNumThreads(1)
    w=m.load(weights)
    if len(w['bases'])!=6: raise ValueError('Full regional model required')
    v20=m.M.load()
    views=[]
    for _,image in predict20.previous.images(paths):
        a=R.measure(image,*part.engines())
        if a is not None and np.isfinite(a).all(): views.append(a)
    result=dict(field_validated=False,usable_views=len(views))
    for key,(score,status) in [('v20',m.M.compare(v20,views)),('v21',m.compare(w,views))]:
        result[key]=dict(status=status,experimental_bia_pct=score)
    return result


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--same-session',required=True,action='store_true')
    cli.add_argument('--weights',type=Path,default=CACHE/'cpu/full.npz')
    cli.add_argument('photos',type=Path,nargs='+')
    args=cli.parse_args()
    try:
        print(json.dumps(run(args.photos,args.weights),allow_nan=False,indent=2))
    except (ValueError,OSError,cv2.error) as e:
        cli.error(str(e))
