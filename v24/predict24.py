"""Compare all four versions on distinct photos of one consenting adult at one visit."""
import argparse
import json
from pathlib import Path
import model24 as m
import predict23 as p


def load():
    hybrid=m.load()
    parent,cor=m.prior.load()
    other,w=p.load()
    if not m.prior.fingerprint(parent)==m.prior.fingerprint(other)==m.prior.fingerprint(hybrid[0]):
        raise ValueError('Mismatched reference models')
    return hybrid,cor,w


def compare(models,views):
    hybrid,cor,w=models
    v=hybrid[0]
    a=m.prior.decision(v,cor,views)
    b=p.compare(v,w,views)
    c=m.decision(hybrid,views)
    if a['v21']!=b['v21']:
        raise ValueError('Mismatched base scores')
    return dict(field_validated=False,complete=len(views),status=[a['status'],b['status'],c['status']],
                versions=['v21','v22','v23','v24'],standard=[a['v21'],a['v22'],b['v23'],c['v24']])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--same-session',required=True,action='store_true')
    cli.add_argument('photos',type=Path,nargs='+')
    args=cli.parse_args()
    if not 2<=len(args.photos)<=4:
        cli.error('Supply two to four distinct photos')
    try:
        views,_=p.predict22.extract(img for _,img in p.predict22.predict20.previous.images(args.photos))
        print(json.dumps(compare(load(),views),allow_nan=False,indent=2))
    except (ValueError,OSError) as exc:
        cli.error(str(exc))
