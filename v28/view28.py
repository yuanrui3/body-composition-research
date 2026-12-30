"""Second rendering for the regional model."""
import cv2,numpy as np,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'rerun_v28'
sys.path[:0]=[str(ROOT/'v27'),str(ROOT/'v20')]
import regions27 as reg
from regions27 import R
import model27 as m

def supplement(rgb,pose,net):
    # A second, independently detected rendering of the same view.
    return reg.process(cv2.resize(rgb,None,fx=.94,fy=.94,interpolation=cv2.INTER_AREA),pose,net)
