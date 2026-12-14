"""Movement pilot with both the original and revised background geometry."""
from pathlib import Path
from collections import Counter
import argparse, hashlib, json, os, re, sys
import numpy as np
from scipy import ndimage as ndi
from core import describe
from workbook import norm
from legacy import decode, describe_clip as original, W, H

def videos(root):
    paths = {}
    for p in sorted(root.rglob('*')):
        if p.suffix.lower() not in ('.mp4','.mov','.m4v') or p.name.startswith('._'):
            continue
        m = re.fullmatch(r'(\d\d[FM]_[^\W\d_]{2})_(?:FULL_MOVEMENT_NO-FACE|MOVEMENT)\.(?:MP4|MOV|M4V)', norm(p.name))
        if not m: raise ValueError('Review filename format')
        if m[1] in paths: raise ValueError('Duplicate clip ID')
        paths[m[1]] = p
    return paths

def segment(im):
    left = np.median(im[:,97:123],axis=1)
    right = np.median(im[:,261:287],axis=1)
    t = np.clip((np.arange(96,288)-110)/164,0,1)[None,:,None]
    bg = left[:,None,:]*(1-t)+right[:,None,:]*t
    region = np.max(np.abs(im[:,96:288]-bg),axis=2)>30
    mask = np.zeros((H,W),bool)
    mask[:,96:288] = region
    lab,n = ndi.label(ndi.binary_closing(mask,iterations=2,border_value=0))
    if not n: return None
    c = lab==(np.argmax(np.bincount(lab.ravel())[1:])+1)
    ys,xs = np.nonzero(c)
    if ys.min()<=2 or ys.max()>=H-3 or abs(xs.mean()-W/2)>.15*W: return None
    if xs.min()<=96 or xs.max()>=287: return None
    return ndi.binary_fill_holes(c)

def shoulder(c):
    yy = np.flatnonzero(c.any(axis=1))
    rows = c[yy[np.rint(np.linspace(.17,.25,11)*(len(yy)-1)).astype(int)]]
    widths = W-rows.argmax(1)-rows[:,::-1].argmax(1)
    return float(np.median(widths)/len(yy))

def accepted(frames):
    for i,im in enumerate(frames):
        if not .15<=i/len(frames)<=.85: continue
        c = segment(im)
        if c is None: continue
        d,reason = describe(c)
        if not reason: yield (i,d[0],d[1],shoulder(c))

def summarize(good,total):
    mid = min(good,key=lambda f:(abs(f[0]-total/2),-f[2]))[1]
    z = np.stack([f[1] for f in good])
    multi = np.quantile(z,[.15,.5,.85],axis=0).ravel()
    ranked = sorted(good,key=lambda f:f[3])
    k = int(np.ceil(.2*len(good)))
    best = lambda rows:max(rows,key=lambda f:f[2])[1]
    wide, narrow = best(ranked[-k:]),best(ranked[:k])
    second_wide = sorted(ranked[-k:],key=lambda f:-f[2])[1][1]
    return [v.tolist() for v in (mid,multi,best(good),wide,narrow,second_wide)]

def describe_clip(frames,extras=False):
    if len(frames)<12: return None,'short'
    good = list(accepted(frames))
    if len(good)<6: return None,'insufficient_masks'
    features = summarize(good,len(frames))
    return (features if extras else features[:2]),len(good)

def process(frames):
    return original(frames),describe_clip(frames,True)

def collect(rows):
    out = [{},{}]
    hits = [Counter(),Counter()]
    counts = [[],[]]
    seen = set()
    lengths = []
    for key,digest,total,pairs in rows:
        if digest in seen: raise ValueError('Duplicate video')
        seen.add(digest)
        lengths.append(total)
        for j,(d,n) in enumerate(pairs):
            if d is None: hits[j][n]+=1
            else: out[j][key]=d; counts[j].append(n)
        if len(seen)%20==0:
            print('Processed',len(seen),'original and revised accepted',*[len(x) for x in out],file=sys.stderr,flush=True)
    if not seen: raise ValueError('No recognized clips')
    def dist(x):
        if not x: return None
        return dict(zip(['min','p25','median','p75','max'],np.quantile(x,[0,.25,.5,.75,1]).tolist()))
    qc = dict(clips=len(seen),sampled_frames=dist(lengths))
    for i,name in enumerate(['original','revised']):
        qc[name]=dict(valid=len(out[i]),rejections=dict(hits[i]),usable_frames=dist(counts[i]))
    return out,qc

def extract(root):
    os.umask(0o077)
    def rows():
        for key,p in videos(root).items():
            frames=decode(p)
            yield key,hashlib.sha256(frames).hexdigest(),len(frames),process(frames)
    return collect(rows())

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    print(json.dumps(extract(ap.parse_args().root)[1],indent=2))
