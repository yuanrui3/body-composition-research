"""Recompute embeddings directly on original and physically cropped pixels."""
import os,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, cv2
from regions27 import ROOT,CACHE,process
import partial20 as part
sys.path.insert(0,str(ROOT/"v20"))
import replay,acquire
from hashlib import sha256
import subprocess

def studio(buf,ids):
    frames=replay.read_frames(replay.pipe_movie(buf),ids,False)
    # Same first-frame windows as v20. Also crop the second frame for complementary evidence.
    images=list(frames)
    for frame in (frames[0],frames[min(1,len(frames)-1)]):
        images.extend(frame[t:b,l:r].copy() for l,t,r,b in part.WINDOWS)
    return [process(img,*part.engines())[0] for img in images]

def archive(measure=studio,subdir='studio'):
    folder=CACHE/subdir
    folder.mkdir(exist_ok=True,parents=True)
    src=Path(os.environ['BODY_SOURCE'])
    archive=acquire.PRIVATE/'Movement_NoFace.rar'
    items=acquire.entries(archive,src)
    people=acquire.evaluate.cohort(src)
    keys=sorted(people,key=lambda k:sha256(('paired3/'+k).encode()).digest())
    assert len(keys)==106 and all(people[k]['age']>=18 for k in keys)
    todo=[]
    with ThreadPoolExecutor(3 if subdir=='studio' else 2) as pool,subprocess.Popen(['bsdtar','-xOf',str(archive),'*.mov'],stdout=subprocess.PIPE) as proc:
        def collect():
            path,ids,future=todo.pop(0)
            z=np.stack(future.result())
            tmp=path.with_suffix('.tmp.npz')
            if subdir=='studio':np.savez(tmp,ids=ids,full=z[:-6],crops=z[-6:].reshape(2,3,*z.shape[1:]))
            else:np.savez(tmp,ids=ids,full=z)
            tmp.replace(path)
        for j,(key,size) in enumerate(items.items()):
            if j%10==0:print('Archive',j,flush=True)
            buf=bytearray(size)
            if proc.stdout.readinto(buf)!=size:raise ValueError('Truncated')
            if key not in people:continue
            path=folder/f'{keys.index(key)}.npz'
            if path.exists():continue
            with np.load(ROOT/'rerun_v20/embeddings'/path.name) as d:ids=d['ids']
            todo.append((path,ids,pool.submit(measure,buf,ids)))
            if len(todo)>=4:collect()
        while todo:collect()
        if proc.stdout.read(1) or proc.wait():raise ValueError('Archive failure')
    print('Adults',len(list(folder.glob('*.npz'))))

def external():
    from baseline import photos
    import itertools
    it=iter(photos())
    z=[]
    def one(img):return process(img,*part.engines())
    with ThreadPoolExecutor(3) as pool:
        for batch in iter(lambda:list(itertools.islice(it,16)),[]):
            z.extend(pool.map(one,batch))
            if len(z)%80==0:print(len(z),flush=True)
    a,b=zip(*z)
    np.savez(CACHE/'ara.npz',x=np.stack(a).reshape(299,2,*a[0].shape),ambiguous=np.array(b).reshape(299,2))

if __name__=='__main__':
    os.umask(0o077)
    CACHE.mkdir(exist_ok=True,mode=0o700)
    cv2.setNumThreads(1)
    if '--field' in sys.argv:external()
    else:archive()
