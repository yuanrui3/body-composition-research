"""Paired offline comparison for a single consenting adult at one visit."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import model23 as m

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'v22'))
import model22 as previous
import predict22


def load(path=ROOT/'rerun_v23/model.npz'):
    v = previous.base.load(ROOT/'rerun_v21/cpu/full.npz')
    with np.load(path,allow_pickle=False) as data:
        if (str(data['schema'])!='v23-1' or bool(data['field_validated'])
                or str(data['fingerprint'])!=previous.fingerprint(v)):
            raise ValueError('Incompatible fit')
        dims = dict(full_center=6144,full_scale=6144,angles_center=15,angles_scale=15,
                    beta=6144,gamma=15,bias=None)
        w = {k:data[k] for k in dims}
        for k,d in dims.items():
            if w[k].shape!=((d,) if d else ()) or not np.isfinite(w[k]).all():
                raise ValueError('Invalid coefficient array')
            if k.endswith('_scale') and np.any(w[k]<=0):
                raise ValueError('Invalid scale')
    return v,w


def frame_scores(w,x):
    def features(k):
        return m.encode(dict(name=k,center=w[k+'_center'],scale=w[k+'_scale']),x)
    return w['bias'] + features('full') @ w['beta'] + features('angles') @ w['gamma']


def compare(v,w,views):
    a = np.asarray(views,float)
    out = dict(v21=None,v23=None,field_validated=False,complete=len(a))
    if len(a)>=2 and len({z.tobytes() for z in a})!=len(a):
        return dict(out,status='duplicate')
    before,status = previous.base.compare(v,a)
    if before is None:
        return dict(out,status=status)
    chosen = np.linspace(0,len(a)-1,min(len(a),4)).round().astype(int)
    x = previous.base.transform(a[chosen],v['bases'])
    score = float(frame_scores(w,x).mean())
    out.update(v21=before)
    if not v['bounds'][0]<=score<=v['bounds'][1]:
        return dict(out,status='adjusted_range')
    return dict(out,status='supported',v23=score)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--same-session',action='store_true',required=True)
    cli.add_argument('photos',type=Path,nargs='+')
    args = cli.parse_args()
    if not 2<=len(args.photos)<=4:
        cli.error('Supply two to four distinct photos')
    try:
        model,weights = load()
        views,_ = predict22.extract(img for _,img in predict22.predict20.previous.images(args.photos))
        print(json.dumps(compare(model,weights,views),indent=2,allow_nan=False))
    except (ValueError,OSError) as ex:
        cli.error(str(ex))
