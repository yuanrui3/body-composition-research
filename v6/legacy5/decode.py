"""Decode the frozen studio data to aligned small frames and native central patches."""
import hashlib, json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
import argparse
import numpy as np
from video import videos
from extract import extract
from workbook import getdata

def provenance(key,path,out,arrays_pair):
    def digest(path):
        with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    return dict(key=key,source=digest(path),lo=hashlib.sha256(arrays_pair[0]).hexdigest(),
                patch=hashlib.sha256(arrays_pair[1]).hexdigest())

def decode_pair(key,path,out):
    stream=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
         '-show_entries','stream=width,height,duration:stream_side_data=rotation','-of','json',str(path)]))['streams'][0]
    if ((stream['width'],stream['height']) != (3840,2160) or float(stream['duration'])>30 or
        any(item.get('rotation',0) for item in stream.get('side_data_list',[]))):
        raise ValueError('unexpected studio source format')
    out.with_suffix('.json').unlink(missing_ok=True)
    # Same 3 fps cadence as v4. Keep every third native crop for exploratory RGB only.
    low, high = out.with_suffix('.rgb'),out.with_suffix('.patch')
    filters = ('[0:v]fps=3,split[full][src];[full]scale=384:216:flags=area[thumb];'
               "[src]select='not(mod(n,3))',crop=1120:920:1360:680[roi]")
    cmd = ['ffmpeg','-v','error','-nostdin','-threads','2','-filter_complex_threads','1','-i',str(path),
           '-filter_complex',filters]
    for stream, dest in [('[thumb]',low),('[roi]',high)]:
        cmd += ['-map',stream,'-an','-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo','-y',str(dest)]
    subprocess.run(cmd,check=True,stderr=subprocess.PIPE)
    a,b = arrays(out)
    if len(a) < 12 or len(b)!=len(a[::3]): raise ValueError('misaligned frames')
    meta=provenance(key,path,out,(a,b))
    out.with_suffix('.json').write_text(json.dumps(meta))
    return meta['lo']

def arrays(out):
    return tuple(np.memmap(out.with_suffix(ext),mode='r',dtype='uint8').reshape(-1,h,w,3)
                 for ext,h,w in [('.rgb',216,384),('.patch',920,1120)])

def listing(cache,source):
    paths = videos(cache/'movies')
    if paths.keys()!=getdata(source).keys():raise ValueError('Index mismatch')
    return [(key,p,cache/f'{i:03d}') for i,(key,p) in enumerate(paths.items())]

def prepare(cache,source,jobs=2):
    os.umask(0o077)
    if not (cache/'movies').exists():extract(source/'Movement_NoFace.rar',cache/'movies')
    rows=listing(cache,source)
    with ThreadPoolExecutor(jobs) as pool:
        hashes=[]
        for i,h in enumerate(pool.map(lambda t:decode_pair(*t),rows),1):
            hashes.append(h)
            if i%10==0:print('Decoded',i,flush=True)
    if len(hashes)!=len(set(hashes)): raise ValueError('duplicate video')
    print('Verified',len(set(hashes)),'unique videos',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('cache',type=Path)
    p.add_argument('--jobs',type=int,default=2)
    a=p.parse_args()
    prepare(a.cache,a.source,a.jobs)
