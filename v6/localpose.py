"""BlazePose CPU fallback. Needs OpenCV 4.11, NumPy, local converted detector and stock pose_landmark_full.tflite.
Single preselected person only. Does not infer identity, age or visibility of uncovered anatomy.
"""
from pathlib import Path
import numpy as np
import cv2
class Detector:
 def __init__(self,model=None):
  self.net=cv2.dnn.readNetFromONNX(str(model or Path(__file__).with_name('detector.onnx')))
  self.anchors=np.array([[(x+.5)*s,(y+.5)*s] for s,a in ((8,2),(16,2),(32,6)) for y in range(224//s) for x in range(224//s) for _ in range(a)],np.float32)
 def forward(self,img):
  self.net.setInput(cv2.dnn.blobFromImage(img,1/127.5,mean=(127.5,127.5,127.5)))
  a,b=self.net.forward(['x441','x429'])
  return a[0],b[0]
 def roi(self,rgb,thr=.5):
  h,w=rgb.shape[:2];k=224/max(h,w)
  m=np.array([[k,0,(224-k*w)/2],[0,k,(224-k*h)/2]])
  img=cv2.warpAffine(rgb,m,(224,224))
  pts,logits=self.forward(img)
  scores=1/(1+np.exp(-logits.ravel().clip(-40,40)))
  if max(scores)<thr:return None
  valid=scores>=thr
  p=pts[valid];s=scores[valid];a=self.anchors[valid]
  center=p[:,:2]+a
  bounds=np.concatenate((center-p[:,2:4]/2,center+p[:,2:4]/2),axis=1)
  ref=bounds[s.argmax()]
  area=np.maximum(0,np.minimum(bounds[:,2:],ref[2:])-np.maximum(bounds[:,:2],ref[:2])).prod(1)
  iou=area/(np.prod(p[:,2:4],axis=1)+np.prod(p[s.argmax(),2:4])-area+1e-9)
  use=iou>=.3
  if not use.any():return None
  xy=np.average(p[use,4:8].reshape(-1,2,2)+a[use,None],weights=s[use],axis=0)
  center,top=(xy-m[:,2])/k
  delta=top-center
  if np.linalg.norm(delta)<5:return None
  R=np.array([[-delta[1],delta[0]],[-delta[0],-delta[1]]])*128/(1.25*np.dot(delta,delta))
  transform=np.c_[R,128-R@center]
  return transform,float(s.max())

class Pose:
 def __init__(self,landmark=None,detector=None):
  if landmark is None:
   from importlib.util import find_spec
   landmark=Path(find_spec('mediapipe').origin).parent/'modules/pose_landmark/pose_landmark_full.tflite'
  self.det=Detector(detector)
  self.model=cv2.dnn.readNetFromTFLite(str(landmark))
 def infer(self,rgb,det_min=.5,pose_min=.5):
  roi=self.det.roi(rgb,det_min)
  if roi is None:return None
  M,ds=roi
  warped=cv2.warpAffine(rgb,M,(256,256))
  self.model.setInput(cv2.dnn.blobFromImage(warped,scalefactor=1./255.))
  xy,conf,mask=self.model.forward(['Identity','Identity_1','Identity_2'])
  ps=float(conf.ravel()[0])
  if ps<pose_min:return None
  xy=xy.reshape(-1,5)[:33]
  sigmoid=lambda x:1/(1+np.exp(-x.clip(-40,40)))
  inv=cv2.invertAffineTransform(M)
  pred=np.c_[xy[:,:2]@inv[:,:2].T+inv[:,2],sigmoid(xy[:,3:])]
  prob=cv2.warpAffine(sigmoid(mask.squeeze()),inv,(rgb.shape[1],rgb.shape[0]))
  return pred,prob,ds,ps
