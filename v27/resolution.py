"""Replay the v26 detector and RGB windows at the browser's 960-pixel resolution."""
import numpy as np
import extract27 as ex
from regions27 import R,ROOT
def same_pixels(buf,ids):
    images=ex.replay.read_frames(ex.replay.pipe_movie(buf),ids,False)
    out=[]
    for img in images:
        z=R.measure(img,*ex.part.engines())
        out.append(z if z is not None else np.full((6,1024),np.nan))
    return out

if __name__=='__main__':
    ex.os.umask(0o077)
    ex.cv2.setNumThreads(1)
    ex.archive(same_pixels,'browser26')
