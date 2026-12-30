"""Local paired v18 and v19 extraction using the verified v18 archive reader."""
from pathlib import Path
import sys, os
import numpy as np
import cv2
import stable
import acquire

CACHE = stable.ROOT / 'rerun_v19'
# Perturb real scene boundaries while keeping torso pixels unchanged.
CROPS = [(0,0,960,540),(48,16,936,532),(24,8,912,524)]


def measure(path, row):
    pose = stable.media.make_pose()
    net = cv2.dnn.readNetFromONNX(str(stable.rgb18.NET))
    eligible = [i for i,r in enumerate(row) if r.get('full',{}).get('portrait')]
    ids = np.array(eligible)[np.linspace(0,len(eligible)-1,min(4,len(eligible))).round().astype(int)]
    out = []
    for t,(hi,lo) in zip(ids,acquire.selected(path,ids)):
        if t == ids[0]:
            profile = acquire.geometry.measure(lo,pose)['portrait']
            if profile is None or not np.allclose(profile,row[t]['full']['portrait'],atol=1e-6):
                raise ValueError('Cached alignment mismatch')
        both = np.full((2,len(CROPS),1024),np.nan)
        for j,(x,y,u,v) in enumerate(CROPS):
            small,full = lo[y:v,x:u],hi[4*y:4*v,4*x:4*u]
            for model in range(2):
                e,_,_ = stable.feature(small,pose,net,stable=bool(model),native=full)
                if e is not None:
                    both[model,j] = e
        out.append((t,*both))
    return out


if __name__ == '__main__':
    os.umask(0o077)
    CACHE.mkdir(mode=0o700,exist_ok=True)
    archive = acquire.PRIVATE/'Movement_NoFace.rar'
    acquire.PRIVATE = CACHE
    acquire.measure = measure
    acquire.main(archive, Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Downloads')
