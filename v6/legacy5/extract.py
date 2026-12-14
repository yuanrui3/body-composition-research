"""Verify the published RAR and stream each MP4 into a private, flat directory."""
from pathlib import Path
from workbook import norm
import hashlib, subprocess, json, re, argparse, os
def extract(src,dest):
    os.umask(0o077)
    with src.open('rb') as f:md5=hashlib.file_digest(f,'md5').hexdigest()
    if md5!='0f307fe9e253ff8bd74ad70373b00631':raise ValueError('Incomplete or changed movement archive.')
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    names=subprocess.check_output(['bsdtar','-tf',str(src)]).decode().splitlines()
    media=[n for n in names if n.lower().endswith(('.mp4','.mov','.m4v')) and not Path(n).name.startswith('._')]
    if not media or any(n.startswith(('/','-')) or '..' in Path(n).parts for n in media):raise ValueError('Review media list.')
    subprocess.run(['bsdtar','-xf',str(src.resolve()),'-C',str(dest),*media],check=True,stderr=subprocess.DEVNULL)
    print('Extracted',len(media),'videos')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path)
    args=p.parse_args();extract(args.source,args.destination)
