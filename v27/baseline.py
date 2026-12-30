"""Image processing only. Never group ARA images, use their proxy targets or estimate percentages."""
import os,sys,json,threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,cv2
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'v26'))
import predict26 as api
import visibility
CACHE=ROOT/'rerun_v27'
def photos():
    files=sorted((ROOT/'samples/external/ara/images').glob('*.jpg'))
    assert len(files)==299
    for path in files:
        img=api.R.stable.media.photo(path)
        yield img
        yield cv2.resize(img,None,fx=.97,fy=.97,interpolation=cv2.INTER_AREA)

def check(img):
    pose,net=api.part.engines()
    try:rgb,d=api.detect(img,pose)
    except ValueError:return (False,False,False,True)
    if d is None:return (False,False,False,False)
    z=api.R.describe(rgb,d,net)
    if z is None:return (False,False,False,False)
    with lock:frame=parser(rgb,d)
    keep=visibility.assess(frame,True)[0]&np.isfinite(z).all(1)
    sim=api.m.v.support(base,api.m.v.transform(z,base['bases'])[0])
    return (True,keep.sum()>=2,sim,False)

if __name__=='__main__':
    os.umask(0o077)
    CACHE.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    lock=threading.Lock()
    base=api.m.load()[0][0]
    with api.Parser() as parser,ThreadPoolExecutor(3) as pool:
        seq=iter(photos())
        import itertools
        out=[]
        for batch in iter(lambda:list(itertools.islice(seq,16)),[]):
            out.extend(pool.map(check,batch))
            if len(out)%80==0:print(len(out),np.sum(out,axis=0),flush=True)
    a=np.array(out).reshape(299,2,4)
    np.save(CACHE/'baseline.npy',a)
    print('v26 torso, two regions, appearance, ambiguity',a[:,0].sum(0),a.all(1).sum(0))
