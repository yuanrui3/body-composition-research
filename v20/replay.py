"""Low-disk replay of the pinned archive. Stream each movie, retaining only features."""
from pathlib import Path
from hashlib import sha256
import json,os,subprocess
import cv2
import numpy as np
import regions
import partial20 as part
import acquire

CACHE=regions.ROOT/'rerun_v20'

def pipe_movie(buf):
    # For a non-faststart MOV put its final moov before mdat in memory only.
    # This reader is specific to the verified, unfragmented studio archive.
    pos=0
    boxes={}
    while pos<len(buf):
        n=int.from_bytes(buf[pos:pos+4],'big')
        tag=bytes(buf[pos+4:pos+8])
        if n==1: n=int.from_bytes(buf[pos+8:pos+16],'big')
        if n<8 or pos+n>len(buf): raise ValueError('Movie box length')
        if tag in (b'moov',b'mdat') and tag in boxes: raise ValueError('Unsupported movie')
        boxes[tag]=(pos,n)
        pos+=n
    m,size=boxes[b'moov']
    d,_=boxes[b'mdat']
    if m<d:
        return buf
    moov=buf[m:m+size]
    count=0
    for tag,width in ((b'stco',4),(b'co64',8)):
        pos=0
        while (j:=moov.find(tag,pos))>=0:
            num=int.from_bytes(moov[j+8:j+12],'big')
            end=j+12+num*width
            if end>size or int.from_bytes(moov[j-4:j],'big')!=16+num*width:
                raise ValueError('Unexpected offset table')
            for k in range(j+12,end,width):
                old=int.from_bytes(moov[k:k+width],'big')
                if not d<=old<m: raise ValueError('Media offset')
                moov[k:k+width]=(old+size).to_bytes(width,'big')
            count+=1
            pos=end
    if not count: raise ValueError('No offsets')
    del buf[m:m+size]
    buf[d:d]=moov
    return buf


def read_frames(buf,ids,full):
    expr='+'.join(f'eq(n,{i})' for i in ids)
    filt=f"fps=2,select='{expr}'"+('' if full else ',scale=960:540:flags=area')
    cmd=['ffmpeg','-nostdin','-v','error','-xerror','-threads','2','-filter_threads','1',
         '-i','pipe:0','-vf',filt,'-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo','pipe:1']
    h,w=(2160,3840) if full else (540,960)
    return np.frombuffer(subprocess.check_output(cmd,input=buf),np.uint8).reshape(len(ids),h,w,3)


def nowrite(buf,row,need_full):
    eligible=[i for i,r in enumerate(row) if r.get('full',{}).get('portrait')]
    ids=np.array(eligible)[np.linspace(0,len(eligible)-1,min(4,len(eligible))).round().astype(int)]
    if not need_full: ids=ids[:1]
    lo=read_frames(buf,ids,False)
    profile=acquire.geometry.measure(lo[0],regions.stable.media.make_pose())['portrait']
    np.testing.assert_allclose(profile,row[ids[0]]['full']['portrait'],atol=1e-6)
    if need_full:
        hi=read_frames(buf,ids,True)
        z=[]
        for big,small in zip(hi,lo):
            a=regions.measure(small,*part.engines(),big)
            z.append(a if a is not None else np.full((6,1024),np.nan))
        z=np.array(z)
        yield CACHE,dict(ids=ids,hi=z[:,0],lo=z[:,1:])
    vals=[part.inputs(lo[0,y:v,x:u].copy(),*part.engines(),baseline=True) for x,y,u,v in part.WINDOWS]
    yield part.CACHE,dict(ids=ids[:1],hi=[[z for z,_ in vals]],lo=[[old for _,old in vals]])


def main(source):
    os.umask(0o077)
    cv2.setNumThreads(1)
    archive=acquire.PRIVATE/'Movement_NoFace.rar'
    items=acquire.entries(archive,source)
    subjects=acquire.evaluate.cohort(source)
    keys=sorted(subjects,key=lambda k:sha256(('paired3/'+k).encode()).digest())
    data=json.loads((regions.ROOT/'rerun_studio/studio.json').read_text())
    assert len(keys)==106 and all(subjects[k]['age']>=18 for k in keys)
    np.testing.assert_allclose(data['y'],[subjects[k]['fat'] for k in keys],rtol=0,atol=1e-8)
    for cache in (CACHE,part.CACHE):
        (cache/'embeddings').mkdir(parents=True,mode=0o700,exist_ok=True)
    with subprocess.Popen(['bsdtar','-xOf',str(archive),'*.mov'],stdout=subprocess.PIPE) as proc:
        for n,(key,size) in enumerate(items.items()):
            if n%10==0: print('Archive index',n,flush=True)
            i=keys.index(key) if key in subjects else None
            filename=f'{i}.npz'
            need=not (CACHE/'embeddings'/filename).exists()
            if i is None or (not need and (part.CACHE/'embeddings'/filename).exists()):
                while size:
                    z=proc.stdout.read(min(1048576,size))
                    if not z:raise ValueError('Truncated')
                    size-=len(z)
                continue
            buf=bytearray(size)
            if proc.stdout.readinto(buf)!=size:raise ValueError('Truncated')
            for cache,payload in nowrite(pipe_movie(buf),data['rows'][i],need):
                path=cache/'embeddings'/filename
                tmp=path.with_suffix('.partial.npz')
                np.savez(tmp,**payload)
                tmp.replace(path)
            del buf
        if proc.stdout.read(1) or proc.wait():raise ValueError('Archive read')
    print('Done')


if __name__=='__main__':
    main(Path(os.environ.get('BODY_SOURCE',Path.home()/'Downloads')))
