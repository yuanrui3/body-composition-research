"""Verify original sources, then decode a bounded set of timestamps per person."""
from pathlib import Path
from hashlib import sha256,file_digest
import json,os,re,subprocess,sys,tempfile
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import rgb18

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'v6'),str(ROOT/'v6/legacy5'),str(ROOT/'v7')]
import evaluate,workbook,media,geometry
PRIVATE=ROOT/'rerun_v18'
DIGEST='0f307fe9e253ff8bd74ad70373b00631'


def entries(archive,source):
    with archive.open('rb') as f:
        if file_digest(f,'md5').hexdigest()!=DIGEST:
            raise ValueError('Incorrect source')
    raw=subprocess.check_output(['bsdtar','-tvf',str(archive)]).decode().splitlines()
    items={}
    for line in raw:
        if line.startswith('d'):
            continue
        fields=line.split(maxsplit=8)
        n=int(fields[4])
        name=fields[8]
        m=re.fullmatch(r'(\d\d[FM]_[^\W\d_]{2})_(?:FULL_MOVEMENT_NO-FACE|MOVEMENT)\.(?:MP4|MOV|M4V)',workbook.norm(Path(name).name))
        if not m or not 0<n<300000000 or m[1] in items or not line.startswith('-'):
            raise ValueError('Unexpected video entry')
        items[m[1]]=n
    if len(items)!=120 or set(items)!=set(workbook.getdata(source)):
        raise ValueError('Incorrect video index')
    return items


def selected(path,ids):
    stream=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
                   '-show_entries','stream=width,height,duration:stream_side_data=rotation','-of','json',str(path)]))['streams'][0]
    if ((stream['width'],stream['height'])!=(3840,2160) or float(stream['duration'])>30
            or any(item.get('rotation',0) for item in stream.get('side_data_list',[]))):
        raise ValueError('Unexpected recording')
    expr='+'.join(f'eq(n,{i})' for i in ids)
    # The low branch uses the original v6 scaler before RGB conversion.
    filt=f"[0:v]fps=2,select='{expr}',split[native][lo];[lo]scale=960:540:flags=area[small]"
    small=path.with_suffix('.rgb')
    cmd=['ffmpeg','-nostdin','-v','error','-xerror','-threads','2','-filter_complex_threads','1','-i',str(path),
         '-filter_complex',filt,'-map','[small]','-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo',str(small),
         '-map','[native]','-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo','pipe:1']
    native=np.frombuffer(subprocess.check_output(cmd),np.uint8).reshape(-1,2160,3840,3)
    low=np.fromfile(small,np.uint8).reshape(-1,540,960,3)
    if len(native)!=len(ids) or len(low)!=len(ids):
        raise ValueError('Missing timestamps')
    return zip(native,low)


def measure(path,row):
    pose=media.make_pose()
    net=cv2.dnn.readNetFromONNX(str(rgb18.NET))
    eligible=[j for j,f in enumerate(row) if f.get('full',{}).get('portrait')]
    ids=np.array(eligible)[np.linspace(0,len(eligible)-1,min(4,len(eligible))).round().astype(int)]
    found=[]
    for t,(hi,lo) in zip(ids,selected(path,ids)):
        det=pose.infer(lo)
        if pose.det.ambiguous or det is None:
            continue
        # Check the cached alignment on an actual decoded frame per person.
        if t==ids[0]:
            match=geometry.measure(lo,pose)['portrait']
            if match is None or not np.allclose(match,row[t]['full']['portrait'],atol=1e-6):
                raise ValueError('Cached frame mismatch')
        patch=rgb18.crop(lo,det)
        if patch is None:
            continue
        # Same landmarks and mask for both renders. Scale coordinates to source.
        k,p,s,c=det
        k=k.copy()
        k[:,:2]*=4
        native=rgb18.crop(hi,(k,cv2.resize(p,(3840,2160)),s,c))
        if native is None:
            continue
        found.append((t,rgb18.embed(net,native),rgb18.embed(net,patch)))
    return found


def main(archive,source):
    os.umask(0o077)
    cv2.setNumThreads(1)
    items=entries(archive,source)
    subjects=evaluate.cohort(source)
    keys=sorted(subjects,key=lambda k:sha256(('paired3/'+k).encode()).digest())
    data=json.loads((ROOT/'rerun_studio/studio.json').read_text())
    assert len(keys)==106 and all(subjects[k]['age']>=18 for k in keys)
    np.testing.assert_allclose(data['y'],[subjects[k]['fat'] for k in keys],rtol=0,atol=1e-8)
    print('Verified archive and matched cohort',len(items),len(keys),flush=True)
    dest=PRIVATE/'embeddings'
    dest.mkdir(mode=0o700,exist_ok=True)
    def process(i,blob):
        with tempfile.TemporaryDirectory(dir=PRIVATE) as folder:
            path=Path(folder)/'clip.mov'
            path.write_bytes(blob)
            del blob
            features=measure(path,data['rows'][i])
        tmp=dest/f'{i}.partial.npz'
        np.savez(tmp,ids=[v[0] for v in features],hi=[v[1] for v in features],lo=[v[2] for v in features])
        tmp.replace(dest/f'{i}.npz')
    # Only two recordings are decoded at once. Never extract archive paths.
    with subprocess.Popen(['bsdtar','-xOf',str(archive),'*.mov'],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as reader, ThreadPoolExecutor(2) as pool:
        jobs=[]
        for key,size in items.items():
            if len(jobs)>=2:
                jobs.pop(0).result()
            blob=reader.stdout.read(size)
            if len(blob)!=size or blob[4:8] not in (b'ftyp',b'wide',b'mdat'):
                raise ValueError('Movie alignment error')
            if key in subjects:
                i=keys.index(key)
                if not (dest/f'{i}.npz').exists():
                    jobs.append(pool.submit(process,i,blob))
                if keys.index(key)%10==0:
                    print('Completed',len(list(dest.glob('[0-9]*.npz'))),flush=True)
            del blob
        if reader.stdout.read(1) or reader.wait():
            raise ValueError('Archive stream error')
        for job in jobs:
            job.result()
    print('Finished',len(list(dest.glob('[0-9]*.npz'))),'adults')


if __name__=='__main__':
    main(PRIVATE/'Movement_NoFace.rar',Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Downloads')
