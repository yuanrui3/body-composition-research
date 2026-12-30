"""Frozen, masked torso embeddings. No identity or demographic features."""
from pathlib import Path
import json
import numpy as np
import cv2

HERE=Path(__file__).resolve().parent
NET=HERE.parent/'rerun_v18/backbone.onnx'
WEIGHTS=HERE/'weights.json'


def crop(rgb,det):
    if det is None:
        return None
    joints,mask,score,conf=det
    if min(score,conf)<.65 or not np.isfinite(joints).all():
        return None
    a,b,c,d=joints[[11,12,23,24]]
    origin=(a[:2]+b[:2])*.5
    axis=(c[:2]+d[:2])*.5-origin
    size=np.linalg.norm(axis)
    if size<70 or min(a[2],b[2],c[2],d[2])<.60:
        return None
    down=axis/size
    right=np.array([down[1],-down[0]])
    if down[1]<.72 or (a[:2]-b[:2]) @ right/size<.265:
        return None
    # Same normalized window on 4K and low-resolution frames. Exclude head.
    R=np.stack([right,down])*(224/(1.4*size))
    mat=np.c_[R,np.array([112,-6.4])-R @ origin]
    p=cv2.warpAffine(mask,mat,(224,224),borderValue=-1)
    if (p[12:154,94:130]>.55).mean()<.89 or (p>.55).mean()<.16:
        return None
    im=cv2.warpAffine(rgb,mat,(224,224)).astype(np.float32)
    z=(im/255-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
    z*=np.clip((p-.35)/.3,0,1)[:,:,None]
    return np.ascontiguousarray(z.transpose(2,0,1)[None])


def embed(net,x):
    net.setInput(x)
    z=net.forward()[0].mean((1,2)).astype(float)
    size=np.linalg.norm(z)
    if z.shape!=(1024,) or size<=0 or not np.isfinite(size):
        raise ValueError('Invalid RGB embedding')
    return z/size


def load():
    w=json.loads(WEIGHTS.read_text())
    if w['schema']!='v18-rgb-1' or w['field_validated'] is not False:
        raise ValueError('Invalid RGB model')
    return {k:np.array(v) if isinstance(v,list) else v for k,v in w.items()}


def compare(w,features):
    if len(features)<2:
        return None,'need_views'
    a=np.asarray(features)
    if not np.isfinite(a).all():
        return None,'range'
    a=a[np.linspace(0,len(a)-1,min(4,len(a))).round().astype(int)]
    sim=a.mean(0) @ w['direction']
    if sim<w['min_sim']:
        return None,'appearance'
    z=(a-w['center']) @ w['proj']
    logits=z @ w['query']
    att=np.exp(logits-logits.max())
    pred=w['mean']+w['sd']*((att @ z/att.sum()) @ w['beta']+w['bias'])
    if not w['bounds'][0]<=pred<=w['bounds'][1]:
        return None,'range'
    return float(pred),'supported'


def predict(w,features):
    return compare(w,features)[0]
