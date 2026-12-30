"""One v19 embedding plus five regional embeddings per original image."""
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'v19'))
import stable
from stable import rgb18

NAMES = ('torso','shoulders','arms','abdomen','hips','thighs')
MEAN = np.array([.485,.456,.406],np.float32)
SD = np.array([.229,.224,.225],np.float32)


def region_patch(rgb,mask,center,across,along,size):
    # Square window in source pixels, rotation only, no aspect ratio change.
    R = np.stack([across,along])*(224./size)
    M = np.c_[R,np.array([112.,112.])-R @ center]
    p = cv2.warpAffine(mask,M,(224,224),borderValue=-1)
    if (p>.55).mean()<.12:
        return None
    im = cv2.warpAffine(rgb,M,(224,224)).astype(np.float32)
    z = (im/255-MEAN)/SD
    z *= np.clip((p-.35)/.30,0,1)[:,:,None]
    return np.ascontiguousarray(z.transpose(2,0,1)[None])


def describe(rgb,det,net):
    main = rgb18.crop(rgb,det)
    if main is None:
        return None
    k,mask,_,_ = det
    top = k[11:13,:2].mean(0)
    hips = k[23:25,:2].mean(0)
    length = np.linalg.norm(hips-top)
    down = (hips-top)/length
    right = np.array([down[1],-down[0]])
    features = np.full((len(NAMES),1024),np.nan)
    features[0] = rgb18.embed(net,main)

    def encode(center,side,direction=1):
        patch = region_patch(rgb,mask,center,direction*right,down,side*length)
        return None if patch is None else rgb18.embed(net,patch)
    # Shoulder girdle, abdomen, pelvis, upper legs. Never sample the head.
    for i,offset,side in [(1,.48,.96),(3,.65,.66),(4,1.,.88),(5,1.46,.86)]:
        vec = encode(top+offset*down*length,side)
        if vec is not None:
            features[i] = vec
    arms = []
    for j,sign in ((11,1),(12,-1)):
        if k[j+2,2]<.6:
            continue
        center = (k[j,:2]+k[j+2,:2])/2
        if (center-top) @ down < .20*length:
            continue
        vec = encode(center,.40,sign)
        if vec is not None:
            arms.append(vec)
    if arms:
        features[2] = np.mean(arms,axis=0)
        features[2] /= np.linalg.norm(features[2])
    return features


def measure(img,pose,net,native=None):
    box = stable.content_box(img)
    if box is None:
        return None
    x,y,u,v = box
    rgb = np.ascontiguousarray(img[y:v,x:u])
    det,_,_ = stable.detect(rgb,pose)
    if det is None or rgb18.crop(rgb,det) is None:
        return None
    if native is not None:
        if native.shape != (4*img.shape[0],4*img.shape[1],3):
            raise ValueError('Expected 4x matched original')
        rgb = native[4*y:4*v,4*x:4*u]
        k,m,s,c = det
        k = k.copy()
        k[:,:2] *= 4
        det = (k,cv2.resize(m,rgb.shape[1::-1]),s,c)
    return describe(rgb,det,net)
