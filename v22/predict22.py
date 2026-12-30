"""Compare the same unique images from one visit. Leave both gated outputs intact."""
from pathlib import Path
import sys,json,hashlib,argparse
import numpy as np
import cv2
import model22 as m
from augment import part,R
import predict20


def extract(images):
    cv2.setNumThreads(1)
    pose,net=part.engines()
    seen=set()
    views=[]
    complete=[]
    for i,img in enumerate(images):
        if i>=20: raise ValueError('Too many inputs')
        key=hashlib.sha256(img.tobytes()).digest()
        if key in seen: raise ValueError('Duplicate input')
        seen.add(key)
        z=R.measure(img,pose,net)
        if pose.det.ambiguous: raise ValueError('Ambiguous view')
        if z is not None and np.isfinite(z).all():
            views.append(z)
            complete.append(i+1)
    return views,complete


def run(images,diagnostic=False):
    v,w=m.load()
    views,idx=extract(images)
    result=m.decision(v,w,views)
    result.update(complete=len(views),field_validated=False)
    if diagnostic and len(views)>=2 and result['status']!='duplicate':
        pick=np.linspace(0,len(views)-1,min(4,len(views))).round().astype(int)
        x=m.base.transform(np.asarray(views)[pick],v['bases']).mean(0)
        result['selected']=[idx[j] for j in pick]
        result['raw_only']=m.raw_pair(v,w,x)
        singles=np.array([m.raw_pair(v,w,m.base.transform(z,v['bases'])) for z in views])
        result['raw_single_min_max']=[singles.min(0).tolist(),singles.max(0).tolist()]
    return result


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--same-session',required=True,action='store_true',help='One consenting adult, one visit')
    cli.add_argument('photos',type=Path,nargs='+')
    args=cli.parse_args()
    if len(args.photos)>4: cli.error('Supply one to four photos')
    print(json.dumps(run(image for _,image in predict20.previous.images(args.photos)),indent=2))
