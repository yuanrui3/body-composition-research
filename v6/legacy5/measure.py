"""Reproduction cache with sensitive intermediate values. Keep it private."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from decode import listing,arrays,provenance
from torso import DEFAULT_CROP,observations,summarize,crop_frames
from details import probes
from video import describe_clip

def measure(job):
    key,src,out=job
    frames,hi=arrays(out)
    meta=provenance(key,src,out,(frames,hi))
    if meta!=json.loads(out.with_suffix('.json').read_text()):
        raise ValueError('Source and cache mismatch')
    result={'digest':meta['lo']}
    # Each model starts independently from its own pixels.
    for label,box in [('crop',DEFAULT_CROP),('tight',(96,38,288,130)),('topcut',(96,47,288,152))]:
        obs=observations(crop_frames(frames,box))
        result[label+'_n']=len(obs)
        x=summarize(obs)
        if x is not None:
            result[label]=x.tolist()
            if label=='crop':result['detail']=probes(obs,hi)
    full,_=describe_clip(frames,True)
    if full is not None:
        result['v4']=full[1]
        result['v4_median']=full[1][6:12]
    return key,result

def run(cache,source,jobs=2):
    os.umask(0o077)
    rows=listing(cache,source)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results={}
        for i,(k,row) in enumerate(pool.map(measure,rows),1):
            results[k]=row
            if i%10==0:print('Measured',i,flush=True)
    if len({v['digest'] for v in results.values()})!=len(rows):raise ValueError('Repeated video')
    print({k:sum(k in r for r in results.values()) for k in ('crop','v4','tight','topcut')})
    print('RGB eligible',sum('native' in r.get('detail',{}) for r in results.values()))
    (cache/'features.json').write_text(json.dumps(results,allow_nan=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('cache',type=Path)
    p.add_argument('--jobs',type=int,default=2)
    a=p.parse_args()
    run(a.cache,a.source,a.jobs)
