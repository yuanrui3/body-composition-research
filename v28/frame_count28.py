"""Frozen v28 held-out scaling test. Stream only newly needed eligible frames."""
from study28 import np,s,v,m,ROOT,CACHE,corrections,os
from view28 import cv2,reg,supplement
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,subprocess
import replay
from replay import part,acquire
from collections import Counter

def trajectory(h,coef,seq):
    # Follow the native helper's admission rule, with one clip throughout.
    accepted=[]
    out=[]
    for frame in seq:
        if frame is None:break  # ambiguous subject, stop the session
        if frame[:,0].any():
            accepted.append(frame)
            _,used=v.pool(h,accepted,[0]*len(accepted))
            if len(accepted)-1 not in used:accepted.pop()
        row,used=v.pool(h,accepted,[0]*len(accepted))
        p,_=v.predict(h,coef,row)
        out.append([p if m.tier(row[:,0]>0)==0 else np.nan,len(used)])
    return np.asarray(out).reshape(-1,2)

def spread(ids,original):
    order=list(original)
    while len(order)<len(ids):
        order.append(max(ids,key=lambda j:min(abs(j-l) for l in order)))
    return order

def measure(i,buf,ids,full,h,coef):
    with np.load(m.CACHE/'studio'/f'{i}.npz') as a,np.load(CACHE/'studio'/f'{i}.npz') as b:
        original=a['ids'].tolist()
        np.testing.assert_array_equal(original,b['ids'])
        extra=b['extra']
    assert original==np.array(ids)[np.linspace(0,len(ids)-1,min(len(ids),4)).round().astype(int)].tolist()
    frames={j:v.merge(h,x,y) for j,x,y in zip(original,full,extra)}
    missing=[j for j in ids if j not in frames]
    if missing:
        pose,net=part.engines()
        for j,rgb in zip(missing,replay.read_frames(replay.pipe_movie(buf),missing,False)):
            a,bad=reg.process(rgb,pose,net)
            b,bad2=supplement(rgb,pose,net)
            frames[j]=None if bad or bad2 else v.merge(h,a,b)
    ans=np.full((2,20,2),np.nan)
    for k,order in enumerate([ids,spread(ids,original)]):
        trace=trajectory(h,coef,[frames[j] for j in order])
        ans[k,:len(trace)]=trace
    return i,ans

def main():
    os.umask(0o077)
    cv2.setNumThreads(1)
    groups,y,f=s.load()
    folds=np.arange(len(y))%5
    lean=f&(y<20)
    fits=s.crossfit(groups,y,folds,lean)
    coefs=corrections(groups,y,folds,lean,fits)
    np.testing.assert_allclose(coefs[5],v.load(m.load()))
    src=Path(os.environ['BODY_SOURCE'])
    archive=acquire.PRIVATE/'Movement_NoFace.rar'
    items=acquire.entries(archive,src)
    people=acquire.evaluate.cohort(src)
    keys=sorted(people,key=lambda k:sha256(('paired3/'+k).encode()).digest())
    rows=json.loads((ROOT/'rerun_studio/studio.json').read_text())['rows']
    assert len(keys)==len(rows)==106 and all(people[k]['age']>=18 for k in keys)
    ids=[[j for j,row in enumerate(group) if row.get('full',{}).get('portrait')] for group in rows]
    print('eligible',sum(map(len,ids)),Counter(map(len,ids)),flush=True)
    scores=np.full((106,2,20,2),np.nan)
    queue=[]
    done=0
    def collect():
        nonlocal done
        i,ans=queue.pop(0).result()
        scores[i]=ans
        done+=1
        if done%10==0:print('Adults',done,flush=True)
    with ThreadPoolExecutor(3) as pool,subprocess.Popen(['bsdtar','-xOf',str(archive),'*.mov'],stdout=subprocess.PIPE) as proc:
        for key,size in items.items():
            buf=bytearray(size)
            if proc.stdout.readinto(buf)!=size:raise ValueError('Truncated')
            if key not in people:continue
            i=keys.index(key)
            k=folds[i]
            queue.append(pool.submit(measure,i,buf,ids[i],groups[i][0],fits[k][0],coefs[k]))
            if len(queue)>=3:collect()
        while queue:collect()
        if proc.stdout.read(1) or proc.wait():raise ValueError('Archive error')
    assert done==106
    np.savez(CACHE/'frame_count.npz',scores=scores,counts=list(map(len,ids)))
    print('Done',done)
if __name__=='__main__':main()
