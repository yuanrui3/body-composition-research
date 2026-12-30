"""Stream missing v28 regional observations into a small ignored cache. No raw frames."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'rerun_v29'
sys.path.insert(0,str(ROOT/'v28'))
from frame_count28 import np,cv2,os,replay,part,reg,supplement,m,acquire,sha256,json,subprocess,ThreadPoolExecutor

def one(path,buf,missing):
    pose,net=part.engines()
    data=[]
    for rgb in replay.read_frames(replay.pipe_movie(buf),missing,False):
        a,bad=reg.process(rgb,pose,net)
        b,bad2=supplement(rgb,pose,net)
        data.append((a,b,bad or bad2))
    a,b,bad=zip(*data)
    temp=path.with_suffix('.tmp.npz')
    np.savez_compressed(temp,ids=missing,a=a,b=b,bad=bad)
    temp.replace(path)

def all_ids():
    rows=json.loads((ROOT/'rerun_studio/studio.json').read_text())['rows']
    ids=[[j for j,row in enumerate(group) if row.get('full',{}).get('portrait')] for group in rows]
    assert len(ids)==106 and sum(map(len,ids))==952
    return ids

def main():
    os.umask(0o077)
    cv2.setNumThreads(1)
    (CACHE/'studio').mkdir(parents=True,exist_ok=True)
    src=Path(os.environ['BODY_SOURCE'])
    archive=acquire.PRIVATE/'Movement_NoFace.rar'
    items=acquire.entries(archive,src)
    people=acquire.evaluate.cohort(src)
    keys=sorted(people,key=lambda k:sha256(('paired3/'+k).encode()).digest())
    ids=all_ids()
    assert len(keys)==106 and all(people[k]['age']>=18 for k in keys)
    queue=[]
    with ThreadPoolExecutor(3) as pool,subprocess.Popen(['bsdtar','-xOf',str(archive),'*.mov'],stdout=subprocess.PIPE) as proc:
        for n,(key,size) in enumerate(items.items()):
            if n%10==0:print('Archive',n,flush=True)
            buf=bytearray(size)
            if proc.stdout.readinto(buf)!=size:raise ValueError('Truncated')
            if key not in people:continue
            i=keys.index(key)
            path=CACHE/'studio'/f'{i}.npz'
            if path.exists():continue
            with np.load(m.CACHE/'studio'/path.name) as d:
                missing=[j for j in ids[i] if j not in d['ids']]
            if missing:queue.append(pool.submit(one,path,buf,missing))
            if len(queue)>=3:queue.pop(0).result()
        for fut in queue:fut.result()
        if proc.stdout.read(1) or proc.wait():raise ValueError('Archive error')
    print('Complete',len(list((CACHE/'studio').glob('*.npz'))))

if __name__=='__main__':main()
