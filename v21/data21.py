"""Construct private studio differences. BIA, demographics and held-out styles stay local."""
import os
import numpy as np
from augment import CACHE,STYLES,study,part


def load():
    legacy,bags,y,f=study.load()
    center=np.full((len(y),7,1024),np.nan)
    first=np.full_like(center,np.nan)
    styles=[]
    for i,b in enumerate(bags):
        with np.load(CACHE/'embeddings'/f'{i}.npz') as d:
            assert tuple(d['styles'])==STYLES
            styles.append(np.concatenate([d['full'],d['upper'][:,None,:]],axis=1))
            if len(b)>=2:
                first[i,:6]=b[0]
                center[i,:6]=b.mean(0)
                j=int(d['idx'])
                np.testing.assert_allclose(legacy[i][1,j,0],b[0,0],atol=1e-6)
            else: assert int(d['idx'])==-1
        with np.load(part.CACHE/'embeddings'/f'{i}.npz') as d:
            center[i,6]=first[i,6]=d['hi'][0,0,0]
    styles=np.stack(styles).transpose(0,2,1,3).astype(float)
    assert styles.shape==(106,7,6,1024)
    valid=np.isfinite(first).all(-1)
    assert np.array_equal(valid,np.isfinite(styles).all((-1,-2)))
    np.testing.assert_array_equal(valid.sum(0),[100]*6+[76])
    np.testing.assert_allclose(np.linalg.norm(styles[valid],axis=-1),1,atol=1e-5)
    return legacy,bags,y,f,center,first,styles


def differences(first,styles):
    return np.ascontiguousarray(styles[:,:,:-1]-first[:,:,None,:],dtype=np.float32)


if __name__=='__main__':
    os.umask(0o077)
    *_,first,styles=load()
    np.save(CACHE/'differences.npy',differences(first,styles))
