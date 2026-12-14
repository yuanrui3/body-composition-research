"""Evaluate the fixed RGB response against HyperVein masks. No fitting."""
import argparse, hashlib, io, json
from pathlib import Path
import re, zipfile
import numpy as np
from PIL import Image
from vascular import response, features

EXPECTED_MD5='b6100d6a2bdbdeb0721355e6db2b0859'


def metrics(target, score):
    """Tie-aware pixel AP, area under ROC and top 5% mask F1."""
    y,s=target.ravel(),score.ravel()
    if y.shape!=s.shape or not (0<y.sum()<y.size) or not np.isfinite(s).all():
        raise ValueError('unusable target or score')
    order=np.argsort(-s,kind='stable')
    hits=y[order].astype(int)
    change=np.r_[np.flatnonzero(np.diff(s[order])!=0),len(s)-1]
    tp=np.cumsum(hits)[change]
    fp=change+1-tp
    pr=tp/(tp+fp)
    tpr=np.r_[0.,tp/tp[-1]]
    fpr=np.r_[0.,fp/fp[-1]]
    pick=s>=np.quantile(s,.95)
    both=np.count_nonzero(y & pick)
    return dict(prevalence=float(y.mean()),average_precision=float(np.sum(np.diff(tpr)*pr)),
                auroc=float((np.trapezoid if hasattr(np,"trapezoid") else np.trapz)(tpr,fpr)),
                top5_f1=float(2*both/(int(pick.sum())+int(y.sum()))))


def frame(rgb,target):
    if rgb.shape[:2]!=target.shape:
        raise ValueError('RGB and mask shapes do not align')
    h,w=target.shape
    k=max(3,round(.05*min(h,w)))
    region=np.s_[k:-k,k:-k]
    g=target[region]
    gt=g>=128
    clear=(g==255)|(g==0)
    native=response(rgb)[region]
    small=np.asarray(Image.fromarray(rgb).resize((w//4,h//4),Image.Resampling.BOX))
    coarse=np.asarray(Image.fromarray(response(small).astype(np.float32)).resize(
        (w,h),Image.Resampling.BILINEAR))[region]
    compressed=io.BytesIO()
    Image.fromarray(rgb).save(compressed,format='JPEG',quality=65,subsampling=2)
    compressed.seek(0)
    with Image.open(compressed) as im:
        jpeg=response(np.asarray(im.convert('RGB')))[region]
    return dict(full=metrics(gt,native),small=metrics(gt,coarse),
                jpeg65=metrics(gt,jpeg),
                rotated=metrics(np.rot90(gt,2),native),
                without_border=metrics(gt[clear],native[clear]),
                qc_passed=features(rgb)['vein_score'] is not None)


def load_pairs(path):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream,'md5').hexdigest()!=EXPECTED_MD5:
            raise ValueError('HyperVein 20544429 Dataset.zip MD5 mismatch')
    with zipfile.ZipFile(path) as z:
        names=[p for p in z.namelist() if re.fullmatch(r'S[0-9]{3}_[LR]_[AH]_RGB\.tif',Path(p).name)]
        if len(names)!=8:raise ValueError('expected eight images')
        for p in sorted(names):
            with Image.open(io.BytesIO(z.read(p))) as img:
                if img.mode!='RGB':raise ValueError(f'unexpected pixel format {img.mode}')
                rgb=np.asarray(img)
            with Image.open(io.BytesIO(z.read(p.replace('_RGB.tif','_GT.tif')))) as mask:
                g=np.asarray(mask.convert('L'))
                levels=np.unique(g)
                if levels[-1]!=255 or levels[0]!=0:raise ValueError('unexpected mask range')
                y=g
            yield ('arms' if '_A_' in p else 'hands'),rgb,y


def average(frames):
    return dict(n=len(frames),qc_passes=int(sum(r['qc_passed'] for r in frames)),
                **{k:{m:float(np.mean([r[k][m] for r in frames])) for m in frames[0][k]}
                   for k in ('full','small','rotated','jpeg65','without_border')})


def pilot(path):
    """Accept only matched complete HyperVein arm and hand TIFFs. Hash each member."""
    seen=set()
    hashes={}
    scores=dict(arms=[],hands=[])
    for fn in sorted(path.glob('S???_?_?_RGB.tif')):
        if not re.fullmatch(r'S[0-9]{3}_[LR]_[AH]_RGB[.]tif',fn.name): continue
        label=fn.with_name(fn.name.replace('_RGB','_GT'))
        if not label.exists():continue
        for f in (fn,label):
            hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
        with Image.open(fn) as rgb_image, Image.open(label) as mask:
            rgb=np.asarray(rgb_image.convert('RGB'))
            g=np.asarray(mask.convert('L'))
            if np.max(g)!=255 or np.min(g)!=0:raise ValueError('expected a 0 to 255 label')
            scores['arms' if '_A_' in fn.name else 'hands'].append(frame(rgb,g))
            seen.add(fn.name[:4])
    if not scores['arms']: raise ValueError('no complete TIFF pairs')
    return dict(source='https://zenodo.org/records/20544429',sha256=hashes,subjects=len(seen),
                summary='Available paired TIFFs only. Unweighted means over images.',
                **{k:average(v) for k,v in scores.items() if v})


def evaluate(path):
    if path.is_dir():return pilot(path)
    rows=dict(arms=[],hands=[])
    for label,rgb,gt in load_pairs(path):
        rows[label].append(frame(rgb,gt))
    if any(len(v)!=4 for v in rows.values()):raise ValueError('body-region count mismatch')
    return dict(source='https://zenodo.org/records/20544429',md5=EXPECTED_MD5,
                subjects=2,summary='Unweighted means over images. Detection only.',
                **{k:average(v) for k,v in rows.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    report=json.dumps(evaluate(a.archive),allow_nan=False,indent=2)+'\n'
    if a.output:a.output.write_text(report)
    print(report)
