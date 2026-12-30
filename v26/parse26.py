"""Pose-normalized scene cues. No face recognition or persistent image records."""
import numpy as np
import cv2,sys,os,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PRIVATE=ROOT/'rerun_v26'
sys.path[:0]=[str(ROOT/k) for k in ('v24','v25','v20')]
import regions as R
import partial20 as part

class Parser:
    def __enter__(self):
        exe=os.environ.get('BODY_PARSE_PYTHON',sys.executable)
        self.proc=subprocess.Popen([exe,'-B','-W','ignore::FutureWarning',str(Path(__file__).with_name('parse_worker.py'))],
                                   stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        return self
    def __exit__(self,*args):
        self.proc.stdin.close()
        if self.proc.wait() and args[0] is None:raise RuntimeError('Offline parser failed')
        self.proc.stdout.close()
    def __call__(self,img,det):
        k,mask,_,_=det
        top=k[11:13,:2].mean(0)
        dy=k[23:25,:2].mean(0)-top
        length=np.linalg.norm(dy)
        down=dy/length
        mat=np.stack(([down[1],-down[0]],down))*128/length
        mat=np.c_[mat,np.array([128.,96.])-mat @ top]
        joints=k.copy()
        joints[:,:2]=k[:,:2] @ mat[:,:2].T+mat[:,2]
        rgb=cv2.warpAffine(img,mat,(256,384))
        fg=cv2.warpAffine(mask,mat,(256,384),borderValue=-1)
        self.proc.stdin.write(rgb.tobytes())
        self.proc.stdin.flush()
        buf=self.proc.stdout.read(2*384*256)
        if len(buf)!=2*384*256:raise RuntimeError('Missing semantic labels')
        lab,confidence=np.frombuffer(buf,np.uint8).reshape(2,384,256)
        lines=cv2.HoughLinesP(cv2.Canny(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),45,105),
                              1,np.pi/180,23,minLineLength=36,maxLineGap=5)
        segments=np.zeros((96,4),np.int16)
        if lines is not None:
            a=lines[:,0]
            order=np.argsort(-np.linalg.norm(a[:,:2]-a[:,2:],axis=1))[:96]
            segments[:len(order)]=a[order]
        return dict(lab=lab,confidence=confidence,fg=np.where(fg<-.1,0,np.where(fg>.55,2,1)).astype(np.uint8),
                    k=joints[11:].astype(np.float32),lines=segments)


def detect(rgb,pose):
    box=R.stable.content_box(rgb)
    if box is None:return None,None
    x,y,u,b=box
    img=np.ascontiguousarray(rgb[y:b,x:u])
    det,status,_=R.stable.detect(img,pose)
    if status=='ambiguous':raise ValueError('Ambiguous frame')
    return img,det
