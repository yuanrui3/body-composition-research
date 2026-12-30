"""Fixed augmentations only on masked, aligned studio network inputs."""
import sys,os,json
from pathlib import Path
from hashlib import sha256
import subprocess
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'v20'))
import replay
import study20 as study
import regions as R
import partial20 as part

CACHE=ROOT/'rerun_v21'
STYLES=('dim_jpeg','framing','texture','stripe','soft','heldout')
def transform(patch,name):
    z=patch[0].transpose(1,2,0).copy()
    fg=np.any(z!=0,axis=2)
    rgb=np.clip(z*R.SD+R.MEAN,0,1)
    if name=='dim_jpeg':
        ok,jpg=cv2.imencode('.jpg',(rgb[:,:,::-1]*155).astype('uint8'),[cv2.IMWRITE_JPEG_QUALITY,52])
        if not ok: raise ValueError('JPEG encoding')
        rgb=cv2.imdecode(jpg,cv2.IMREAD_COLOR)[:,:,::-1]/np.float32(255)
    elif name=='framing':
        m=cv2.getRotationMatrix2D((112,112),4,1.10)
        m[:,2]+=[7,-6]
        return np.ascontiguousarray(cv2.warpAffine(z,m,(224,224)).transpose(2,0,1)[None])
    elif name=='texture':
        gray=rgb.mean(2,keepdims=True)
        rgb=np.clip(.25*rgb+.75*gray+1.5*(rgb-cv2.GaussianBlur(rgb,(7,7),1.7)),0,1)
    elif name=='stripe':
        # Patch-level occlusion proxy, not a garment simulation.
        rgb[85:126,46:180]=np.array([.20,.23,.28])
    elif name=='soft':
        rgb=cv2.resize(cv2.resize(rgb,(60,60),interpolation=cv2.INTER_AREA),(224,224))
    elif name=='heldout':
        # Test-only light and framing combination.
        x=np.linspace(.62,1.18,224,dtype=np.float32)[None,:,None]
        rgb=np.clip(rgb**.78*x*[1.08,.98,.91],0,1).astype('float32')
    else: raise ValueError('Unknown transform')
    z=(rgb-R.MEAN)/R.SD
    z[~fg]=0
    if name=='heldout':
        z=cv2.warpAffine(z,np.array([[.96,0,-2],[0,.96,9]],np.float32),(224,224))
    return np.ascontiguousarray(z.transpose(2,0,1)[None])


class Recorder:
    def __init__(self,net):
        self.net=net
        self.patches=[]
    def setInput(self,x):
        self.patches.append(x.copy())
        self.net.setInput(x)
    def forward(self):
        return self.net.forward()


def variations(rec,upper=False):
    if not upper and len(rec.patches) not in (6,7):
        raise ValueError('Incomplete region set')
    out=[]
    for name in STYLES:
        parts=[R.rgb18.embed(rec.net,transform(p,name)) for p in rec.patches]
        if upper:
            out.append(parts[0])
        else:
            arms=np.mean(parts[5:],0)
            out.append([parts[0],parts[1],arms/np.linalg.norm(arms),*parts[2:5]])
    return np.array(out,dtype=np.float32)


def one(i,buf,legacy):
    pose,net=part.engines()
    matched=np.flatnonzero(np.isfinite(legacy[:,:,0]).all((0,2)))
    with np.load(study.CACHE/'embeddings'/f'{i}.npz') as a:
        ids=a['ids']
        idx=matched[0] if len(matched)>=2 else None
        desired=ids[[0]] if idx is None or idx==0 else ids[[0,idx]]
        low=replay.read_frames(buf,desired,False)
        full=np.full((len(STYLES),6,1024),np.nan,dtype=np.float32)
        if idx is not None:
            high=replay.read_frames(buf,[ids[idx]],True)[0]
            rec=Recorder(net)
            z=R.measure(low[-1],pose,rec,high)
            np.testing.assert_allclose(z,np.vstack([a['hi'][idx],a['lo'][idx]]),atol=1e-6,rtol=0)
            full=variations(rec)
    with np.load(part.CACHE/'embeddings'/f'{i}.npz') as a:
        original=a['hi'][0,0,0]
        upper=np.full((len(STYLES),1024),np.nan,dtype=np.float32)
        if np.isfinite(original).all():
            x,y,u,v=part.WINDOWS[0]
            rec=Recorder(net)
            z,_=part.inputs(low[0,y:v,x:u].copy(),pose,rec,baseline=True)
            np.testing.assert_allclose(z[0],original,atol=1e-6,rtol=0)
            upper=variations(rec,True)
    return dict(full=full,upper=upper,idx=-1 if idx is None else idx,styles=STYLES)


def main():
    os.umask(0o077)
    cv2.setNumThreads(1)
    dest=CACHE/'embeddings'
    dest.mkdir(parents=True,mode=0o700,exist_ok=True)
    archive=replay.acquire.PRIVATE/'Movement_NoFace.rar'
    items=replay.acquire.entries(archive,study.SOURCE)
    keys=sorted(replay.acquire.evaluate.cohort(study.SOURCE),key=lambda k:sha256(('paired3/'+k).encode()).digest())
    legacy,bags,y,f=study.load()
    with subprocess.Popen(['bsdtar','-xOf',str(archive),'*.mov'],stdout=subprocess.PIPE) as proc:
        for key,size in items.items():
            i=keys.index(key) if key in keys else None
            path=dest/f'{i}.npz'
            if i is None or path.exists():
                while size:
                    data=proc.stdout.read(min(1048576,size))
                    if not data: raise ValueError('Truncated archive')
                    size-=len(data)
                continue
            buf=bytearray(size)
            if proc.stdout.readinto(buf)!=size: raise ValueError('Truncated archive')
            result=one(i,replay.pipe_movie(buf),legacy[i])
            del buf
            tmp=path.with_suffix('.temp.npz')
            np.savez(tmp,**result)
            tmp.replace(path)
            n=len(list(dest.glob('*.npz')))
            if n%5==0 or n==1: print(n,'of',len(y),flush=True)
        if proc.stdout.read(1) or proc.wait(): raise ValueError('Archive read')
    print('Studio complete')


if __name__=='__main__': main()
