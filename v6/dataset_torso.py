"""Open 299-photo torso benchmark, solely for testing image processing.
Source credit: MasterMIARFID / ARA. CC BY-NC 4.0.
https://huggingface.co/datasets/MasterMIARFID/gold_label_male_torso_dataset
The target labels are EfficientNet predictions and are deliberately ignored.
No ages or subject IDs are supplied. Do not infer age or measure prediction error.
"""
from pathlib import Path
import argparse, hashlib, io, json, os, urllib.request, statistics
from PIL import Image, ImageOps

REV='331ad1572ebadca22f02f90f93453b5592292c29'
REPO='https://huggingface.co/datasets/MasterMIARFID/gold_label_male_torso_dataset'
SHA='2b302aa0159ce912c1e6fea54d65516b4fdb41105bbdc3daddfdce5a995f64d4'

def field_images(data):
    """Read the image column only. This optional diagnostic needs PyArrow."""
    from pyarrow.parquet import ParquetFile
    pf=ParquetFile(io.BytesIO(data))
    if pf.schema_arrow.names!=['image','wbfp'] or pf.metadata.num_rows!=299:
        raise ValueError('Unexpected file schema')
    for batch in pf.iter_batches(batch_size=8,columns=['image']):
        for item in batch.to_pylist():yield item['image']['bytes']

def run(source,root):
    root.mkdir(parents=True,exist_ok=True)
    data=source.read_bytes()
    if hashlib.sha256(data).hexdigest()!=SHA:raise ValueError('Changed source. Expected '+SHA)
    target=root/'images'
    target.mkdir(exist_ok=True)
    w=[];h=[];unique=set();formats={}
    for idx,raw in enumerate(field_images(data)):
        with Image.open(io.BytesIO(raw)) as im:
            if im.format not in ('JPEG','PNG','WEBP'):raise ValueError('check input image')
            formats[im.format]=formats.get(im.format,0)+1
            render=ImageOps.exif_transpose(im).convert('RGB')
            w.append(render.width);h.append(render.height)
            unique.add(hashlib.sha256(render.tobytes()).hexdigest())
            filename=target/f'{idx:03d}.jpg'
            if im.format=='JPEG' and im.getexif().get(274,1)==1:
                filename.write_bytes(raw)
            else:render.save(filename,quality=98,subsampling=0)
    if len(w)!=299 or len(list(target.glob('*.jpg')))!=299:raise ValueError('image count mismatch')
    summary=lambda x:{'min':min(x),'median':statistics.median(x),'max':max(x)}
    report={'corpus':REPO,'revision':REV,'source_sha256':SHA,'formats':formats,
            'images':len(w),'unique_pixel_arrays':len(unique),'width_px':summary(w),'height_px':summary(h),
            'short_side_at_least_512':sum(min(a,b)>=512 for a,b in zip(w,h)),
            'license':'CC BY-NC 4.0','target':'Model-generated labels ignored','ages':'Unavailable'}
    (root/'torso_qc.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,help='private working directory')
    p.add_argument('--source',type=Path,required=True,help='local copy of the original public parquet file')
    a=p.parse_args()
    run(a.source,a.root)
