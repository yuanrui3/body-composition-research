"""Stream the local archive once. Save only private labels, masks, joints and line segments."""
import os,json,subprocess
from hashlib import sha256
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from parse26 import Parser,PRIVATE,ROOT,part,detect,cv2
import sys
sys.path.insert(0,str(ROOT/"v20"))
import replay
import acquire

def prepare(buf,ids):
    lo=replay.read_frames(replay.pipe_movie(buf),ids,False)
    pose,_=part.engines()
    return [detect(img,pose) for img in lo]

def main():
    os.umask(0o077)
    cv2.setNumThreads(1)
    folder=PRIVATE/'maps'
    folder.mkdir(exist_ok=True,parents=True,mode=0o700)
    src=Path(os.environ['BODY_SOURCE'])
    archive=acquire.PRIVATE/'Movement_NoFace.rar'
    items=acquire.entries(archive,src)
    people=acquire.evaluate.cohort(src)
    keys=sorted(people,key=lambda k:sha256(('paired3/'+k).encode()).digest())
    assert len(keys)==106
    todo=[]
    with Parser() as parser,ThreadPoolExecutor(max_workers=2) as pool,subprocess.Popen(['bsdtar','-xOf',str(archive),'*.mov'],stdout=subprocess.PIPE) as proc:
        def collect():
            i,path,ids,future=todo.pop(0)
            records=[]
            for img,det in future.result():
                if det is None:raise ValueError('Pose not reproduced')
                records.append(parser(img,det))
            tmp=path.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,ids=ids,**{k:np.stack([r[k] for r in records]) for k in records[0]})
            tmp.replace(path)
        for j,(key,size) in enumerate(items.items()):
            if j%10==0:print('Archive',j,'/120',flush=True)
            i=keys.index(key) if key in people else None
            path=folder/f'{i}.npz'
            if i is None or path.exists():
                while size:
                    partbuf=proc.stdout.read(min(size,1048576))
                    if not partbuf:raise ValueError('Truncated')
                    size-=len(partbuf)
                continue
            with np.load(ROOT/'rerun_v19/embeddings'/path.name) as data:
                ids=data['ids'][np.isfinite(data['hi'][:,0]).all(-1)&np.isfinite(data['lo'][:,0]).all(-1)]
            buf=bytearray(size)
            if proc.stdout.readinto(buf)!=size:raise ValueError('Incomplete archive')
            todo.append((i,path,ids,pool.submit(prepare,buf,ids)))
            if len(todo)>=4:collect()
        while todo:collect()
        if proc.stdout.read(1) or proc.wait():raise ValueError('Archive failure')
    print('Verified',len(list(folder.glob('*.npz'))),'adults')

if __name__=='__main__':main()
