"""Post hoc repeat of the main crop after shrinking the input by three percent."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import cv2
import numpy as np
from analyze import HERE, load, save, matrix, VIEWS, labels, crossfit, contrast
from measure import field_study, measure


def revised(path):
    pose=field_study.detector()
    with np.load(path,allow_pickle=False) as data:
        x=data['selected'][100:270,380:600]
    return {'resize': measure(cv2.resize(x,None,fx=.97,fy=.97,interpolation=cv2.INTER_AREA),
                             pose,mass=True)}


def run(cache,source,jobs):
    rows=load(cache/'mass.json')['studio']
    y, women=labels(source)
    data={name:matrix(rows,name) for name in VIEWS}
    with ProcessPoolExecutor(jobs) as pool:
        other=list(pool.map(revised,sorted((cache/'frames').glob('*.npz'))))
    if len(other)!=len(y):
        raise ValueError('Frame count changed')
    data['resize']=matrix(other,'resize')
    pred,base,_=crossfit(data,y,np.arange(len(y))%5)
    x, z=pred['primary'], pred['resize']
    output={}
    for name,flag in [('all',np.ones(len(y),bool)),('women',women),('men',~women)]:
        both=flag & np.isfinite(x) & np.isfinite(z)
        gap=abs(x[both]-z[both])
        output[name]=dict(offered=int(flag.sum()),before=int(np.isfinite(x[flag]).sum()),
                          after=int(np.isfinite(z[flag]).sum()),both=int(both.sum()),
                          original=contrast(x,base,y,both),resized=contrast(z,base,y,both))
        if len(gap)>=5:
            output[name].update(mean_absolute_gap=float(gap.mean()),p90_gap=float(np.quantile(gap,.9)))
    print(output['all'])
    save(HERE/'resizing.json',output)


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    parser.add_argument('source',type=Path)
    parser.add_argument('--jobs',type=int,default=3)
    a=parser.parse_args()
    run(a.cache,a.source,a.jobs)
