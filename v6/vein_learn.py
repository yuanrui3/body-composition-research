"""Supervised RGB vessel-ranking head. No adiposity or health output."""
from pathlib import Path
import argparse
import json
import hashlib
from io import BytesIO
import zipfile
import re

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from scipy.special import expit

from vascular import _valid
from vein_eval import EXPECTED_MD5, metrics

WEIGHTS=Path(__file__).with_name('vein_learn_weights.json')
SCHEMA='hv-visible-logit-1'
PENALTY=.05
PER_CLASS=2048
SCALES=(.008,.020,.042)
CHANNELS=('red_green','red_blue','intensity')
KINDS=('center','surround','major','minor','ridge','slope')
COLUMNS=[f'{channel}_{scale:g}_{kind}' for channel in CHANNELS for scale in SCALES for kind in KINDS]


def interior(shape):
    k=max(3,round(.05*min(shape[:2])))
    return np.s_[k:-k,k:-k]


def stack(rgb):
    """Local photometric features. Each image is processed without labels or peers."""
    r,g,b=np.moveaxis(np.log(rgb.astype(np.float32)+8),-1,0)
    z=[]
    for base in (r-g,r-b,(r+g+b)/3.):
        # Remove a per-patch offset. No other image contributes to this transform.
        channel=base-np.median(base)
        for frac in SCALES:
            scale=max(1.,min(rgb.shape[:2])*frac)
            local=gaussian_filter(channel,scale)
            distant=gaussian_filter(channel,scale*2.5)
            # Rotation-invariant coordinates of the smoothed Hessian.
            dy,dx=np.gradient(local)
            yy,yx=np.gradient(dy)
            _,xx=np.gradient(dx)
            gap=np.hypot(xx-yy,2*yx)
            major=(xx+yy+gap)*(.5*scale**2)
            minor=(xx+yy-gap)*(.5*scale**2)
            ridge=np.maximum(major-np.abs(minor),0.)
            slope=np.hypot(dy,dx)*scale
            z.extend((local,local-distant,major,minor,ridge,slope))
    return np.stack(z,axis=-1)


def train_samples(x,y,seed):
    """Apply only to a training image. Sample equal counts per image and class."""
    rng=np.random.default_rng(seed)
    indexes=[]
    for cls in (False,True):
        idx=np.flatnonzero(y.ravel()==cls)
        if not len(idx):raise ValueError('both pixel classes required')
        indexes.extend(rng.choice(idx,PER_CLASS,replace=len(idx)<PER_CLASS))
    return x.reshape(-1,x.shape[-1])[indexes],y.ravel()[indexes]


def fit(samples):
    x,y=zip(*samples)
    a=np.concatenate(x).astype(float)
    target=np.concatenate(y).astype(float)
    if not np.isfinite(a).all() or a.shape[1]!=len(COLUMNS):
        raise ValueError('non-finite features or wrong width')
    mu=a.mean(0)
    sd=a.std(0)
    sd[sd<1e-8]=1.
    z=np.column_stack((np.ones(len(a)),np.clip((a-mu)/sd,-5,5)))
    def loss(beta):
        score=z@beta
        val=np.mean(np.logaddexp(0.,score)-target*score)+.5*PENALTY*(beta[1:]@beta[1:])
        grad=z.T@(expit(score)-target)/len(score)
        grad[1:]+=PENALTY*beta[1:]
        return val,grad
    run=minimize(loss,np.zeros(z.shape[1]),method='L-BFGS-B',jac=True,
                 options=dict(gtol=1e-8,ftol=1e-11,maxiter=300))
    if not run.success:raise RuntimeError(str(run.message))
    return dict(schema=SCHEMA,columns=COLUMNS,penalty=PENALTY,center=mu.tolist(),
                scale=sd.tolist(),bias=float(run.x[0]),coef=run.x[1:].tolist(),
                train_images=len(samples),sampled_pixels=len(target),
                calibrated_probability=False,source='https://zenodo.org/records/20544429')


def predict(x,model):
    if model['schema']!=SCHEMA or model['columns']!=COLUMNS or x.shape[-1]!=len(COLUMNS):
        raise ValueError('incompatible features or weights')
    flat=x.reshape(-1,x.shape[-1])
    out=np.empty(len(flat))
    mu=np.asarray(model['center'])
    sd=np.asarray(model['scale'])
    coeff=np.asarray(model['coef'])
    for start in range(0,len(out),16384):
        end=min(start+16384,len(out))
        z=np.clip((flat[start:end]-mu)/sd,-5,5)
        out[start:end]=expit(z@coeff+model['bias'])
    return out.reshape(x.shape[:-1])


def features(rgb):
    """Input a bare limb patch in uint8 RGB. Returns a unitless diagnostic scalar."""
    reason=_valid(rgb)
    if reason:return dict(vein_score=None,reason=reason)
    if not WEIGHTS.exists():return dict(vein_score=None,reason='no_trained_weights')
    im=np.asarray(rgb)
    if max(im.shape[:2])>640:
        h,w=im.shape[:2]
        ratio=640/max(h,w)
        if round(min(h,w)*ratio)<28:return dict(vein_score=None,reason='extreme_aspect')
        im=np.asarray(Image.fromarray(im).resize((round(w*ratio),round(h*ratio)),Image.Resampling.BOX))
    model=json.loads(WEIGHTS.read_text())
    scores=predict(stack(im)[interior(im.shape)],model)
    return dict(vein_score=float(np.mean(scores)),reason=None,
                units='mean_balanced_pixel_score',pixels=int(scores.size),
                calibrated_probability=False,model=SCHEMA)


def pairs(path):
    if path.is_dir():
        files=sorted(path.glob('S???_?_?_RGB.tif'))
        if len(files)!=8:raise ValueError('Need eight matched pairs')
        for fn in files:
            person,side,region,_=fn.name.split('_')
            with Image.open(fn) as im, Image.open(fn.with_name(fn.name.replace('_RGB','_GT'))) as label:
                rgb=np.asarray(im.convert('RGB'))
                target=np.asarray(label.convert('L'))
            if target.shape!=rgb.shape[:2] or _valid(rgb):raise ValueError('invalid image')
            yield person,side,'arms' if region=='A' else 'hands',rgb,target>=128
        return
    with path.open('rb') as f:
        if hashlib.file_digest(f,'md5').hexdigest()!=EXPECTED_MD5:
            raise ValueError('expected HyperVein Dataset.zip from Zenodo 20544429')
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            match=re.fullmatch(r'(S[0-9]{3})_([LR])_([AH])_RGB[.]tif',Path(name).name)
            if not match:continue
            person,side,region=match.groups()
            with Image.open(BytesIO(z.read(name))) as im, Image.open(BytesIO(z.read(
                    name.replace('_RGB.tif','_GT.tif')))) as mask:
                rgb=np.asarray(im.convert('RGB'))
                gt=np.asarray(mask.convert('L'))
            if gt.shape!=rgb.shape[:2] or _valid(rgb):
                raise ValueError('invalid image dimensions or visibility')
            yield person,side,'arms' if region=='A' else 'hands',rgb,gt>=128


def folds(rows):
    subjects=sorted({r[0] for r in rows})
    if len(subjects)<2:raise ValueError('holdout needs distinct participants')
    for person in subjects:
        train=[i for i,r in enumerate(rows) if r[0]!=person]
        test=[i for i,r in enumerate(rows) if r[0]==person]
        if not train or not test:raise ValueError('empty split')
        yield train,test


def score_summary(rows):
    out={}
    for region in ('arms','hands'):
        part=[r for r in rows if r[0]==region]
        out[region]=dict(n_images=len(part))
        for k,key in enumerate(('detector','rotated'),1):
            out[region][key]={name:float(np.mean([r[k][name] for r in part])) for name in part[0][k]}
    return out


def evaluate(path):
    rows=list(pairs(path))
    subjects=sorted({r[0] for r in rows})
    expected={(s,j,region) for s in subjects for j in ('L','R') for region in ('arms','hands')}
    if len(subjects)!=2 or len(rows)!=8 or {r[:3] for r in rows}!=expected:
        raise ValueError('require all arms and hands for both people')
    # Keep only sampled vectors between fits. No shared normalization or labels.
    samples={}
    def training(idx):
        available=[]
        for i in idx:
            if i not in samples:
                _,_,_,rgb,gt=rows[i]
                roi=interior(gt.shape)
                samples[i]=train_samples(stack(rgb)[roi],gt[roi],6801+i)
            available.append(samples[i])
        return fit(available)
    report=dict(source='https://zenodo.org/records/20544429',md5=None if path.is_dir() else EXPECTED_MD5,
                n_people=len(subjects),images=len(rows),penalty=PENALTY,features=len(COLUMNS),
                per_class_per_image=PER_CLASS,held_out_folds=[])
    scored=[]
    for train,test in folds(rows):
        model=training(train)
        subset=[]
        for i in test:
            _,_,region,rgb,gt=rows[i]
            roi=interior(gt.shape)
            response=predict(stack(rgb)[roi],model)
            target=gt[roi]
            subset.append((region,metrics(target,response),metrics(np.rot90(target,2),response)))
        report['held_out_folds'].append(score_summary(subset))
        scored.extend(subset)
    report['macro_by_region']=score_summary(scored)
    # Freeze evaluation before fitting the deployment head.
    final=training(range(len(rows)))
    return report,final


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--out',type=Path,default=Path('.'))
    args=p.parse_args()
    summary,weights=evaluate(args.archive)
    args.out.mkdir(parents=True,exist_ok=True)
    for label,obj in [('results',summary),('weights',weights)]:
        (args.out/('vein_learn_'+label+'.json')).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))
