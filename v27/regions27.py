"""Local region measurements with independent shoulder and pelvic landmarks."""
from pathlib import Path
import sys
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'rerun_v27'
sys.path.insert(0,str(ROOT/'v20'))
import regions as R

NAMES=('upper','arm','waist','hips','thighs')
D=1024
# Each accepted region contains confidence, shape diagnostics, and an RGB descriptor.
G=6
def empty():
    return np.zeros((len(NAMES),1+G+D),np.float32)


def anchors(rgb,pose):
    """Padding retries support one measurement and never count as additional views."""
    h,w=rgb.shape[:2]
    candidates=[[],[]]
    for t,b in ((0,0),(.12,0),(.25,0),(0,.25),(0,.5),(.32,.36)):
        pad=round(t*h)
        d=pose.infer(cv2.copyMakeBorder(rgb,pad,round(b*h),0,0,cv2.BORDER_CONSTANT))
        if pose.det.ambiguous:raise ValueError('multiple_people')
        if d is None or d[2]<.55 or d[3]<.75:continue
        k=d[0].copy()
        k[:,1]-=pad
        if not np.isfinite(k).all():continue
        for i,j in enumerate((11,23)):
            a=k[j:j+2]
            q=a[:,:2]
            delta=q[0]-q[1]
            span=np.linalg.norm(delta)
            if (a[:,2:]<.62).any() or span<(30,22)[i] or delta[0]<.89*span:continue
            if (q<3).any() or (q>[w-4,h-4]).any():continue
            candidates[i].append((k,d[1][pad:pad+h]))
    for i,seq in enumerate(candidates):
        if len(seq)<2:continue
        j=(11,23)[i]
        pts=np.array([k[j:j+2,:2] for k,_ in seq])
        ref=np.median(pts,0)
        distance=np.linalg.norm(pts-ref,axis=-1).max(1)/max(1,np.linalg.norm(ref[0]-ref[1]))
        keep=distance<=.16
        if keep.sum()<max(2,len(seq)*.6):continue
        k=np.median(np.stack([a for (a,_),ok in zip(seq,keep) if ok]),0)
        mask=np.median(np.stack([m for (_,m),ok in zip(seq,keep) if ok]),0)
        q=k[j:j+2,:2]
        span=np.linalg.norm(q[0]-q[1])
        origin=q.mean(0)
        right=(q[0]-q[1])/span
        down=np.array([-right[1],right[0]])
        conf=k[j:j+2,2:].min()*(1-distance[keep].mean())*(.7+.05*keep.sum())
        yield i,k,mask,origin,right,down,span,conf


def measure(rgb,pose,net):
    out=empty()
    box=R.stable.content_box(rgb)
    if not box:return out
    x,y,u,b=box
    rgb=np.ascontiguousarray(rgb[y:b,x:u])
    if min(rgb.shape[:2])<64:return out
    for i,k,mask,origin,right,down,span,conf in anchors(rgb,pose):
        # Require actual foreground around the local midline. Reject a limb over it.
        moving=np.zeros_like(mask,np.uint8)
        for a in (13,14):
            if min(k[a,2],k[a+2,2])>.45:
                cv2.line(moving,tuple(k[a,:2].astype(int)),tuple(k[a+2,:2].astype(int)),1,max(3,int(span*(.24 if i==0 else .38))))
        if np.min(k[15:17,2])>.50 and np.linalg.norm(k[15,:2]-k[16,:2])<span*2.6:
            cv2.line(moving,tuple(k[15,:2].astype(int)),tuple(k[16,:2].astype(int)),1,max(3,int(span*.14)))
        def add(index,center,side,axis=right):
            if side<18:return
            # Work in the anchor's own scale. No inferred hip center on upper crops.
            mat=np.stack([axis,down])*(96/side)
            mat=np.c_[mat,np.array([48,48])-mat @ center]
            m=cv2.warpAffine(mask,mat,(96,96),borderValue=-1.)
            core=m[31:65,36:60]
            if (core>.55).mean()<.82 or (m<0).mean()>.25:return
            region=m[23:73]>.55
            if index!=1:
                occ=cv2.warpAffine(moving,mat,(96,96))
                if occ[28:68,29:67].mean()>.18:return
                if index in (0,3) and (region[:,0]&region[:,-1]).mean()>.85:
                    # Check if both sides are actually truncated at the image boundary.
                    if (m[:,0]<0).mean()>.35 or (m[:,-1]<0).mean()>.35:return
            im=cv2.warpAffine(rgb,mat,(96,96))
            gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
            inside=(m>.65)
            if gray[inside].std()<4 or np.abs(cv2.Laplacian(gray,cv2.CV_32F))[inside].mean()<.65:return
            patch=R.region_patch(rgb,mask,center,axis,down,side)
            if patch is None:return
            z=R.rgb18.embed(net,patch)
            widths=region.mean(1)
            stats=[*np.quantile(widths,[.1,.5,.9]),widths[:12].mean(),widths[-12:].mean(),inside.mean()]
            weight=conf*(core>.55).mean()*(m>=0).mean()*min(1,side/110)
            if weight>out[index,0]:
                out[index]=np.r_[weight,stats,z]
        if i==0:
            add(0,origin+down*.62*span,1.24*span)
            for a,sign in ((11,1),(12,-1)):
                if k[a+2,2:].min()<.62:continue
                delta=k[a+2,:2]-k[a,:2]
                if not .30*span<delta @ down<1.7*span:continue
                add(1,k[a,:2]+.50*delta,.55*span,sign*right)
        else:
            add(2,origin-.62*span*down,1.72*span)
            add(3,origin+.04*span*down,1.93*span)
            if k[25:27,2].max()>.45:add(4,origin+.84*span*down,1.86*span)
    return out


def process(rgb,pose,net):
    try:return measure(rgb,pose,net),False
    except ValueError as e:
        if str(e)!='multiple_people':raise
        return empty(),True
