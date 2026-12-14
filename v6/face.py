"""Single-image research quality checks. No identity features, demographics or fat prediction."""
import functools, os
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

MODEL_NAME = 'lbpcascade_frontalface_improved.xml'

def model_path():
    supplied = os.environ.get('FACE_LBP_XML')
    if supplied:return Path(supplied)
    for p in (Path(__file__).with_name(MODEL_NAME),
              Path('/opt/homebrew/share/opencv4/lbpcascades') / MODEL_NAME,
              Path('/usr/share/opencv4/lbpcascades') / MODEL_NAME):
        if p.is_file():return p
    return None

@functools.lru_cache(maxsize=2)
def _load(path):
    c=ET.parse(path).getroot().find('cascade')
    if c is None or c.findtext('featureType')!='LBP' or c.findtext('height')!=c.findtext('width'):
        raise ValueError('Use an OpenCV square LBP cascade.')
    size=int(c.findtext('width'))
    rects=[list(map(int,q.findtext('rect').split())) for q in c.find('features')]
    stages=[]
    for s in c.find('stages'):
        trees=[]
        for weak in s.find('weakClassifiers'):
            a,b,k,*words=map(int,weak.findtext('internalNodes').split())
            if (a,b)!=(0,-1) or len(words)!=8:raise ValueError('Expected categorical LBP stumps.')
            left,right=map(float,weak.findtext('leafValues').split())
            values=np.array([left if (words[i//32]>>(i%32))&1 else right for i in range(256)])
            trees.append((*rects[k],values))
        stages.append((float(s.findtext('stageThreshold')),trees))
    return size,stages

def _detect(gray,path):
    size,stages=_load(path)
    h,w=gray.shape
    stack=[]; boxes=[]; origins=[]; chunk=0
    scale=max(1.,max(h,w)/710)
    pic=Image.fromarray(gray)
    while min(h,w)/scale>=size:
        u,v=round(w/scale),round(h/scale)
        thumb=np.asarray(pic.resize((u,v),Image.Resampling.BILINEAR))
        sat=np.pad(thumb,((1,0),(1,0))).cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32)
        y,x=np.mgrid[:v-size+1:3,:u-size+1:3].reshape(2,-1).astype(np.int32)
        stack.append(sat.ravel())
        origins.append(np.column_stack([chunk+y*(u+1)+x,np.full_like(x,u+1)]))
        boxes.append(np.column_stack((x*scale,y*scale,np.full(len(x),size*scale))))
        chunk+=sat.size
        scale*=1.115
    if not stack:return []
    sat=np.concatenate(stack)
    origins=np.vstack(origins); boxes=np.vstack(boxes)
    for threshold,trees in stages:
        start,stride=origins.T
        score=np.zeros(len(start))
        for x,y,dx,dy,lut in trees:
            offset=start+y*stride+x
            step=dy*stride
            vals=[]
            for i in range(4):
                k=offset+i*step
                v0=sat[k]; v1=sat[k+dx]; v2=sat[k+2*dx]; v3=sat[k+3*dx]
                vals.extend((v1-v0,v2-v1,v3-v2))
            cells=[vals[i+3]-vals[i] for i in range(9)]
            code=np.zeros(len(score),np.uint8)
            for i in (0,1,2,5,8,7,6,3):
                code=code*2+(cells[i]>=cells[4])
            score+=lut[code]
        keep=score>=threshold-1.e-5
        origins=origins[keep]; boxes=boxes[keep]
        if not len(boxes):return []
    return _group(boxes)

def _group(boxes):
    groups=[]
    while len(boxes):
        x,y,s=boxes.T
        overlap=lambda d:np.maximum(0,np.minimum((d+s)[:,None],d+s)-np.maximum(d[:,None],d))
        intersection=overlap(x)*overlap(y)
        same=intersection/(s[:,None]**2+s**2-intersection)>.42
        selected=same[np.argmax(same.sum(axis=1))]
        if selected.sum()<3:break
        groups.append((np.median(boxes[selected],axis=0),int(selected.sum())))
        boxes=boxes[~selected]
    return groups

def _radii(face):
    """Intensity/color edges in two strips. The edge can be hair or shadow."""
    smoothed=ndi.gaussian_filter(face.astype(float),(2.3,2.3,0))
    # The 160-px square detector window starts at (40, 40).
    results=[]
    for a,b in [(120,155),(186,212)]:
        halves=[smoothed[a:b,120:],smoothed[a:b,119::-1]]
        radii=[]; jitter=[]; contrast=[]
        for z in halves:
            # Persistent color transition inside a broad lateral search interval.
            d=np.linalg.norm(z[:,12:]-z[:,:-12],axis=-1)/np.sqrt(3)
            lo,hi=round(.245*160)-6,round(.66*160)-6
            d=d[:,lo:hi]
            k=np.argmax(ndi.uniform_filter1d(d,11,axis=0),axis=1)
            radius=k+lo+6
            center=np.median(radius)
            radii.append(float(center))
            jitter.append(float(np.median(abs(radius-center))))
            contrast.append(float(np.median(np.max(d,axis=1))))
        results.append(dict(width=sum(radii), asymmetry=abs(radii[0]-radii[1])/sum(radii),
                            weak_edge=min(contrast), mad=max(jitter)))
    return results

def features(rgb):
    """Return a provisional lower-to-middle visible facial width ratio, or abstain."""
    if not isinstance(rgb,np.ndarray) or rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3:
        raise ValueError('Expected uint8 H x W x 3 RGB')
    path=model_path()
    result=dict(face_ratio=None,face_detected=False,face_count=0,quality={},
                metric='visible_lower_over_middle_width',detector='LBP cascade')
    if path is None or not path.is_file():return dict(result,status='detector_unavailable')
    if min(rgb.shape[:2])<45:return dict(result,status='too_small')
    im=Image.fromarray(rgb)
    try:faces=_detect(np.asarray(im.convert('L')),path)
    except (OSError,ET.ParseError,ValueError):return dict(result,status='detector_unavailable')
    result.update(face_detected=bool(faces),face_count=len(faces))
    if not faces:return dict(result,status='no_face')
    if len(faces)>1:return dict(result,status='multiple_faces')
    (x,y,size),votes=faces[0]
    q=result['quality']
    q.update(votes=votes,face_width_px=round(float(size),1))
    result['bbox_xywh']=[int(round(v)) for v in (x,y,size,size)]
    if size<80:return dict(result,status='low_resolution')
    if min(x,y,im.width-x-size,im.height-y-size)<.25*size:return dict(result,status='face_near_edge')
    rect=x-.25*size,y-.25*size,x+1.25*size,y+1.25*size
    patch=np.asarray(im.crop(rect).resize((240,240),Image.Resampling.BILINEAR))
    mid,low=_radii(patch)
    ratio=low['width']/mid['width']
    q.update(weakest_edge=round(min(mid['weak_edge'],low['weak_edge']),2),
             max_asymmetry=round(max(mid['asymmetry'],low['asymmetry']),3),
             max_edge_mad=round(max(mid['mad'],low['mad']),2))
    if q['weakest_edge']<15:return dict(result,status='low_contrast')
    if q['max_edge_mad']>8:return dict(result,status='unstable_outline')
    if q['max_asymmetry']>.20 or not .49<ratio<1.16:return dict(result,status='pose_or_occlusion')
    return dict(result,face_ratio=round(ratio,5),status='experimental_edge_only')

if __name__=='__main__':
    import argparse,json
    from PIL import ImageOps
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('image',type=Path)
    a=p.parse_args()
    with Image.open(a.image) as im:
        result=features(np.asarray(ImageOps.exif_transpose(im).convert('RGB')))
    print(json.dumps(result,indent=2,allow_nan=False))
