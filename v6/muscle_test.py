"""Deterministic optical sanity checks, no photos or human labels."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter, rotate
from muscle import features, REGIONS


def run():
    y,x=np.mgrid[-1:1:128j,-1:1:128j]
    def line(u):return np.exp(-(u/.083)**2)
    patterns={
        'arm':line(x-.1*y)+.6*line(x+.42),
        'abdomen':line(x)+.82*sum(line(y-j-.08*x*x) for j in (-.38,0,.38)),
        'deltoid':line(np.hypot(x+.43,y-.45)-.92)+.65*line(x-.56+.35*y*y)
    }
    illum=.21*x-.12*y+.06*x*y+.08*y*y
    def rgb(z):
        lum=112*np.exp(z)
        return np.clip(np.rint(lum[...,None]*np.array([1.1,1.,.9])),0,255).astype('uint8')
    def score(z,region):
        result=features(rgb(z),region)
        json.dumps(result,allow_nan=False)
        return result['muscle_score']
    for bad in [np.empty((12,70,3),np.uint8),np.zeros((80,80,3),np.uint8),
                np.full((60,60,3),255,np.uint8),np.ones((128,40),np.uint8),
                np.ones((32,32,3),float)]:
        assert features(bad)['muscle_score'] is None
    assert features(np.full((128,40,3),115,np.uint8),'arm')['muscle_score']==0
    out={}
    for region in REGIONS:
        signal=-.18*patterns[region]
        scenarios={
            'flat':x*0,'illumination_only':illum,'reference':signal,
            'sloped_illumination':signal+illum,'exposure_down':signal-.37,
            'exposure_up':signal+.4, 'tilt_12_deg':rotate(signal,12,reshape=False,mode='reflect'),
            'horizontal_flip':signal[:,::-1],
            'low_contrast':signal*.4,'strong_blur':gaussian_filter(signal,10),
            'log_noise':np.random.default_rng(7).normal(0,.028,signal.shape),
            'stripe_fabric_proxy':.12*np.sin(20*x),
            'cast_shadow_proxy':-.15*line(x+.1*y)
        }
        a={k:score(z,region) for k,z in scenarios.items()}
        out[region]=a
        ref=a['reference']
        assert all(t is not None and 0<=t<=1 for t in a.values())
        assert a['flat']==0
        assert ref>.03 and ref>max(a[k] for k in ['strong_blur','illumination_only','log_noise','low_contrast'])
        assert max(abs(a[k]-ref) for k in ['sloped_illumination','exposure_down','exposure_up'])<.015
        assert abs(a['horizontal_flip']-ref)<.0001
    assert score(-.18*patterns['arm'],'arm')>score(-.18*patterns['arm'].T,'arm')
    return out

if __name__=='__main__':
    print(json.dumps(run(),indent=2,allow_nan=False))
