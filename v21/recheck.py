"""Serial rerun of field images. Stop if v20 geometry or features change."""
import os,cv2,numpy as np
from augment import part,ROOT,CACHE
import stress20

def verify():
    os.umask(0o077)
    cv2.setNumThreads(1)
    files=sorted((ROOT/'samples/external/ara/images').glob('*.jpg'))
    assert len(files)==299
    with np.load(part.CACHE/'ara.npz') as d: a=d['features']
    with np.load(part.CACHE/'stress.npz') as d: idx,z=d['idx'],d['features']
    for i,path in enumerate(files):
        raw=part.field_one(path)
        np.testing.assert_allclose(raw,a[i],atol=1e-6,rtol=0,equal_nan=True)
        if i in idx:
            np.testing.assert_allclose(stress20.perturb(path),z[np.where(idx==i)[0][0]],
                                       atol=1e-6,rtol=0,equal_nan=True)
        if (i+1)%50==0: print(i+1,'checked',flush=True)
    print('Reproduced',len(files),'ARA images and',len(idx),'stress pairs')


if __name__=='__main__': verify()
