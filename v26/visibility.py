"""Anatomical masks and conservative regional evidence checks, in 128 px torso units."""
import cv2
import numpy as np

REGIONS=('torso','shoulders','arms','abdomen','hips','thighs')
Y,X=np.ogrid[:384,:256]
LABELS=('background','torso','arms','hands','legs','equipment')


def capsule(out,a,b,rad):
    cv2.line(out,tuple(np.rint(a).astype(int)),tuple(np.rint(b).astype(int)),1,2*rad)


def parts(frame):
    k=frame['k']
    lab=frame['lab']
    fg=frame['fg']==2
    if lab.shape!=(384,256) or k.shape!=(22,4) or not np.isfinite(k).all():
        raise ValueError('Malformed anatomical input')
    arm=np.zeros_like(lab)
    hand=np.zeros_like(lab)
    legs=np.zeros_like(lab)
    equipment=np.zeros_like(lab)
    forearm=np.zeros_like(lab)
    wrists=[]
    for i in range(2):
        shoulder,elbow,wrist=k[[i,i+2,i+4]]
        hip,knee=k[[i+12,i+14]]
        if elbow[2]>.5:
            capsule(arm,shoulder[:2],elbow[:2],10)
        if wrist[2]>.45:
            if elbow[2]>.45:
                capsule(forearm,elbow[:2],wrist[:2],9)
            ends=k[[i+6,i+8,i+10]]
            ends=ends[ends[:,2]>.35,:2]
            tip=np.median(ends,axis=0) if len(ends) else wrist[:2]
            tip=wrist[:2]+np.clip(tip-wrist[:2],-21,21)
            capsule(hand,wrist[:2],tip,12)
            wrists.append(tip)
        if knee[2]>.35:
            capsule(legs,hip[:2],knee[:2],16)
    # Long edge crossing a grip or joining the two hands. Require alignment and
    # proximity. This flags likely equipment rather than classifying its type.
    if wrists:
        points=np.array(wrists)
        for line in frame['lines']:
            start,end=line.reshape(2,2).astype(float)
            axis=end-start
            length=np.linalg.norm(axis)
            if length<36:continue
            axis/=length
            dist=np.linalg.norm(points-(start+np.clip((points-start) @ axis,0,length)[:,None]*axis),axis=1)
            if dist.min()>13:continue
            if len(wrists)==2:
                delta=points[1]-points[0]
                if abs(axis @ delta)<.94*np.linalg.norm(delta) or np.linalg.norm(delta)>145:continue
                if abs(np.array([-axis[1],axis[0]]) @ delta)>21:continue
            elif length<74 or abs(axis[1])>.30:continue
            capsule(equipment,start,end,6)
    # A carried accessory label is further evidence of non-anatomical material.
    equip=(equipment>0)|((lab==16)&(frame['confidence']>160))
    person=np.zeros_like(lab)
    person[fg]=1
    person[fg & ((legs>0)|(lab==12)|(lab==13)|(Y>232))]=4
    person[fg & ((arm>0)|(forearm>0)|(lab==14)|(lab==15))]=2
    person[fg & (hand>0)]=3
    person[equip]=5
    clothing=np.isin(lab,[4,5,6,7,8,17])&(frame['confidence']>=160)&fg
    return person,clothing,forearm.astype(bool)|hand.astype(bool),equip


def waist_outline(seg,lab):
    """Is a continuous torso contour recoverable through the garment?"""
    if np.isin(lab[145:214,97:159],[5,7,17]).mean()>.20:
        return False
    trunk=seg[145:215]==1
    offsets=np.arange(128)
    sides=[]
    for sign in (-1,1):
        rays=trunk[:,128+sign*offsets]
        length=np.argmax(~rays,axis=1)
        good=(length>=14)&(length<=70)
        if good.mean()<.8:return False
        widths=length[good]
        if np.quantile(abs(np.diff(widths)),.90)>4:return False
        sides.append(np.median(widths))
    return max(sides)<1.7*min(sides)


def assess(frame,outline=False):
    seg,clothes,moving,equip=parts(frame)
    k=frame['k']
    fg=frame['fg']
    keep=np.ones(6,bool)
    reasons=[[] for _ in keep]
    measures=[]
    # Use a narrower center to avoid interpreting normally hanging arms as overlap.
    for i,(top,end,width) in enumerate([(102,212,32),(99,157,40),(99,187,105),(143,218,37),(202,262,46),(228,338,41)]):
        region=(Y>=top)&(Y<end)&(abs(X-128)<width)
        if i==2:
            region=region&(seg==2)
        body=region&(fg==2)
        denom=max(1,int(body.sum()))
        occ=(body&(moving|(seg==3)|(seg==2 if i!=2 else False))).sum()/denom
        fabric=(body&clothes).sum()/denom
        tool=(region&equip).sum()/max(1,int(region.sum()))
        visible=(region&(fg>0)).sum()/max(1,int(region.sum()))
        bare=(body&np.isin(frame['lab'],[12,13])).sum()/denom
        measures.append([occ,fabric,tool,visible,bare])
        def drop(reason):
            keep[i]=False
            reasons[i].append(reason)
        if visible<.84 or denom<120:drop('cropped')
        if occ>[.32,.25,.82,.16,.23,.16][i]:drop('limb')
        if tool>[.055,.038,.09,.025,.03,.02][i]:drop('equipment')
        if i==5 and (bare<.10 and fabric>.50):drop('covered_legs')
        if i==5 and not np.any(k[14:16,2]>.35) and bare<.10:drop('legs_unseen')
        if i==3 and fabric>.92 and not (outline and waist_outline(seg,frame['lab'])):
            drop('covered_abdomen')
        if i in (1,4) and (body&np.isin(frame['lab'],[5,7,17])).sum()/denom>.55:drop('draped_clothing')
        if i==2 and (body&np.isin(frame['lab'],[14,15])).sum()/denom<.20:drop('covered_arms')
    return keep,reasons,np.asarray(measures)


def maps(path):
    with np.load(path,allow_pickle=False) as d:
        a=dict(d)
    return [{k:v[j] for k,v in a.items() if k!='ids'} for j in range(len(a['ids']))]
