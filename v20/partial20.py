"""Stress test visible anchors on actual cropped pixels. Never use uncropped detections."""
from concurrent.futures import ThreadPoolExecutor
import os,threading
import cv2
import numpy as np
import regions as R
import angles, field

CACHE=R.ROOT/'rerun_v20/partial'
NAMES=('upper','lower','portrait')
# Fixed windows at detector resolution. No use of per-person coordinates.
WINDOWS=((380,100,600,270),(365,200,595,490),(360,84,600,404))


def inputs(im,pose,net,baseline=False):
    # Compare the existing portrait or lower-outline geometry before scoring.
    prior=False
    if baseline:
        obs=[R.stable.media.observe(img,pose) for img in field.sizes(im)]
        a=angles.extract(obs)
        prior=(a['original'] is not None or
               (bool(angles.POSE_FLAGS.intersection(a['original_reasons'])) and a['lower'] is not None))
        if any(o.get('error')=='multiple_people' for o in obs):
            return np.full((2,1024),np.nan),False
    anchors=[[],[]]
    h,w=im.shape[:2]
    empty=np.full((2,1024),np.nan)
    for t,b in ((0,0),(.12,0),(.25,0),(0,.25),(0,.5)):
        pad=round(t*h)
        d=pose.infer(cv2.copyMakeBorder(im,pad,round(b*h),0,0,cv2.BORDER_CONSTANT))
        if pose.det.ambiguous:
            return empty,False
        if d is None or d[2]<.55 or d[3]<.75:
            continue
        k,mask=d[:2]
        k[:,1]-=pad
        mask=mask[pad:pad+h]
        for i,j in enumerate((11,23)):
            part=k[j:j+2]
            if (part[:,2:]<.70).any() or not np.isfinite(part).all():
                continue
            q=part[:,:2]
            delta=q[0]-q[1]
            length=np.linalg.norm(delta)
            if length<32 or delta[0]<.95*length or (q<3).any() or (q>[w-4,h-4]).any():
                continue
            anchors[i].append((q.copy(),mask))
    out=empty.copy()
    for i,seq in enumerate(anchors):
        if len(seq)<2: continue
        pts=np.stack([s[0] for s in seq])
        q=np.median(pts,axis=0)
        delta=q[0]-q[1]
        span=np.linalg.norm(delta)
        if np.linalg.norm(pts-q,axis=-1).max()>.16*span: continue
        right=delta/span
        down=np.array([-right[1],right[0]])
        center=q.mean(0)+down*span*(.70 if i==0 else .25)
        side=span*(1.4 if i==0 else 2.25)
        mask=np.median([s[1] for s in seq],axis=0)
        # Require visible foreground and real background on both sides at the anchor.
        line=int(round(q[:,1].mean()))
        band=mask[line-2:line+3].mean(0)>.55
        if band[:3].any() or band[-3:].any() or not band[int(q[:,0].mean())]: continue
        if center[1]<0 or center[1]>=h or center[1]+.2*side>h: continue
        patch=R.region_patch(im,mask,center,right,down,side)
        if patch is not None: out[i]=R.rgb18.embed(net,patch)
    return out,prior


local=threading.local()
_load_lock=threading.Lock()
def engines():
    if not hasattr(local,'net'):
        # OpenCV's TFLite importer can crash during concurrent initialization.
        with _load_lock:
            local.pose=R.stable.media.make_pose()
            local.net=cv2.dnn.readNetFromONNX(str(R.rgb18.NET))
    return local.pose,local.net


def field_one(path):
    img=R.stable.media.photo(path)
    short=cv2.resize(img,None,fx=.97,fy=.97,interpolation=cv2.INTER_AREA)
    return np.stack([inputs(x,*engines())[0] for x in (img,short)])


def external():
    # No body-fat regression or identity operations on field images.
    groups={'ara':sorted((R.ROOT/'samples/external/ara/images').glob('*.jpg'))}
    for tag,files in groups.items():
        if not files: raise FileNotFoundError(tag)
        with ThreadPoolExecutor(2) as pool:
            a=np.stack(list(pool.map(field_one,files)))
        np.savez(CACHE/(tag+'.npz'),features=a)
        print(tag,len(a),flush=True)


if __name__=='__main__':
    os.umask(0o077)
    CACHE.mkdir(mode=0o700,parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    external()
