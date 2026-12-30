"""Redetect the archived v27 timestamps and physical crops at a second scale."""
import os,sys,itertools
import numpy as np
from view28 import CACHE,cv2,supplement
import extract27 as old
from baseline import photos
from concurrent.futures import ThreadPoolExecutor

def process(img):
    return supplement(img,*old.part.engines())

def studio(buf,ids):
    frames=old.replay.read_frames(old.replay.pipe_movie(buf),ids,False)
    crops=[im[t:b,l:r] for im in (frames[0],frames[min(1,len(ids)-1)]) for l,t,r,b in old.part.WINDOWS]
    return [process(img)[0] for img in [*frames,*crops]]

def field_view(img):
    pose,net=old.part.engines()
    pose.infer(img)
    bad=pose.det.ambiguous
    row,ambiguous=supplement(img,pose,net)
    return row,bad or ambiguous

def external():
    seq=iter(photos())
    data=[]
    with ThreadPoolExecutor(2) as pool:
        for batch in iter(lambda:list(itertools.islice(seq,24)),[]):
            data.extend(pool.map(field_view,batch))
    extra,bad=zip(*data)
    assert len(extra)==598
    np.savez_compressed(CACHE/'ara.npz',extra=extra,bad=bad)

if __name__=='__main__':
    os.umask(0o077)
    CACHE.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    if '--field' in sys.argv:
        external()
    else:
        old.CACHE=CACHE
        old.archive(studio)
        for path in (CACHE/'studio').glob('[0-9]*.npz'):
            with np.load(path) as a:
                if 'extra' in a:continue
                temp=path.with_suffix('.converted.npz')
                np.savez_compressed(temp,ids=a['ids'],extra=a['full'],crop_extra=a['crops'])
            temp.replace(path)
