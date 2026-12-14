"""Extract label-free normalized profiles from a fixed indoor camera. No RGB or mask outputs."""
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from core import describe
from workbook import norm
from collections import Counter
import re,subprocess,hashlib,os,argparse,json
W,H=384,216
def decode(path):
    cmd=['ffmpeg','-v','error','-nostdin','-threads','2','-i',str(path),'-t','30','-an','-vf',f'fps=3,scale={W}:{H}:flags=area','-pix_fmt','rgb24','-f','rawvideo','-']
    x=subprocess.run(cmd,capture_output=True)
    if x.returncode:raise ValueError('video decode')
    return np.frombuffer(x.stdout,np.uint8).reshape(-1,H,W,3)
def describe_clip(frames):
    if len(frames)<12:return None,'short'
    # Estimate row-wise background using flanking strips in a fixed studio.
    # Use only central body components, away from entry and exit.
    good=[]
    for i,im in enumerate(frames):
        if not .15<=i/len(frames)<=.85:continue
        a=im.astype(np.int16)
        left=np.median(a[:,55:92,:],axis=1)
        right=np.median(a[:,W-92:W-55,:],axis=1)
        t=np.clip((np.arange(W)-73)/(W-146),0,1)[None,:,None]
        bg=left[:,None,:]*(1-t)+right[:,None,:]*t
        score=np.max(np.abs(a-bg),axis=2)
        mask=score>30
        mask[:,:64]=False;mask[:,-64:]=False
        m=ndi.binary_closing(mask,iterations=2,border_value=0)
        lab,n=ndi.label(m)
        if not n:continue
        c=lab==np.argmax(np.bincount(lab.ravel())[1:])+1
        ys,xs=np.nonzero(c)
        if ys.min()<=2 or ys.max()>=H-3 or abs(xs.mean()-W/2)>.15*W:continue
        if xs.min()<=64 or xs.max()>=W-65:continue
        c=ndi.binary_fill_holes(c)
        d,reason=describe(c)
        if not reason:good.append((i,d[0],d[1]))
    if len(good)<6:return None,'insufficient_masks'
    z=np.stack([d[1] for d in good])
    single=min(good,key=lambda f:(abs(f[0]-len(frames)/2),-f[2]))[1]
    multi=np.quantile(z,[.15,.5,.85],axis=0).ravel()
    return [single.tolist(),multi.tolist()],len(good)
def videos(root):
    paths={}
    for p in sorted(root.rglob('*')):
        if p.suffix.lower() not in ('.mp4','.mov','.m4v') or p.name.startswith('._'):continue
        m=re.match(r'^(\d\d[FM]_[^\W\d_]{2})(?:\W|_|$)',norm(p.name))
        if not m:raise ValueError('Review filename format')
        k=m[1]
        if k in paths:raise ValueError('Duplicate clip ID')
        paths[k]=p
    return paths

def extract(root,dest):
    os.umask(0o077)
    paths=videos(root);out={};hits=Counter();counts=[];seen=set()
    if not paths:raise ValueError('No recognized clips')
    for i,(key,p) in enumerate(paths.items()):
        frames=decode(p)
        digest=hashlib.sha256(frames).digest()
        if digest in seen:raise ValueError('Duplicate video')
        seen.add(digest)
        d,n=describe_clip(frames)
        if d is None:hits[n]+=1
        else:out[key]=d;counts.append(n)
        if (i+1)%20==0:print('Processed',i+1,'accepted',len(out),file=__import__('sys').stderr,flush=True)
    dest.write_text(json.dumps(out))
    qc=dict(clips=len(paths),valid=len(out),rejections=dict(hits),median_frames=float(np.median(counts)) if counts else None)
    print(json.dumps(qc,indent=2))
    return qc
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path);ap.add_argument('private_features',type=Path)
    args=ap.parse_args();extract(args.root,args.private_features)
