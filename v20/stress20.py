"""Re-run detection under low light plus JPEG and under localized obstruction."""
import os
import numpy as np
import cv2
from concurrent.futures import ThreadPoolExecutor
import partial20 as part


def perturb(path):
    image=part.R.stable.media.photo(path)
    h,w=image.shape[:2]
    dark=(image.astype(float)*.60).astype('uint8')
    ok,compressed=cv2.imencode('.jpg',dark[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,55])
    if not ok: raise ValueError('JPEG')
    dark=cv2.imdecode(compressed,cv2.IMREAD_COLOR)[:,:,::-1].copy()
    block=image.copy()
    block[int(.35*h):int(.62*h),int(.44*w):int(.56*w)]=100
    return np.stack([part.inputs(a,*part.engines())[0] for a in (dark,block)])


def main():
    os.umask(0o077)
    cv2.setNumThreads(1)
    files=sorted((part.R.ROOT/'samples/external/ara/images').glob('*.jpg'))
    with np.load(part.CACHE/'ara.npz') as d:
        a=d['features']
    assert len(files)==len(a)==299
    eligible=np.isfinite(a).all((-1,1))
    idx=np.flatnonzero(eligible.any(1))
    with ThreadPoolExecutor(2) as pool:
        z=np.stack(list(pool.map(perturb,[files[i] for i in idx])))
    np.savez(part.CACHE/'stress.npz',idx=idx,features=z)
    print(len(idx),(np.isfinite(z).all(-1)&eligible[idx,None,:]).any(-1).sum(0))


if __name__=='__main__': main()
