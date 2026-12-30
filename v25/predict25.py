"""Check one visit of one consenting adult. No persistence or identity matching."""
import argparse,json
from pathlib import Path
import numpy as np
import model25 as m
import predict24 as old


def five_region_check(parent,alternative,views):
    """A matched control. Require the same complete inputs and support as training."""
    import without_thighs as five
    if m.prev.base.compare(parent[0],views)[0] is None:
        return None
    x=m.prev.base.transform(np.asarray(views),parent[0]['bases']).mean(0)
    head=m.prev.M.raw(alternative[0][1],x[:5])
    ranked,stable=five.score(*alternative,x)
    lo,hi=parent[0]['bounds']
    if all(lo<=r<=hi for r in (head,ranked,stable)):
        return stable
    return None


def compare(parent,w,views):
    if len(views)>4:
        raise ValueError('At most four distinct views')
    before=m.prev.decision(parent,views)
    after=m.decision(parent,w,views)
    out=dict(complete=len(views),v24=before['v24'],**after)
    if after['v25'] is None or len(views)<4:
        return out
    # Independent two-view comparisons, never borrowed frames.
    a=np.asarray(views)
    pairs=[]
    for i in (1,2,3):
        left=[0,i]
        right=[j for j in range(4) if j not in left]
        pair=[m.decision(parent,w,a[g])['v25'] for g in (left,right)]
        if None in pair:
            return dict(out,pair_check='unsupported_pair')
        pairs.append(abs(pair[0]-pair[1]))
    out['max_pair_gap']=max(pairs)
    out['pair_check']='inconsistent' if max(pairs)>4 else 'within_tolerance'
    return out


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--same-session',required=True,action='store_true')
    cli.add_argument('--compare-five',action='store_true',help='Also check the experimental model trained without the thigh crop')
    cli.add_argument('photos',type=Path,nargs='+')
    args=cli.parse_args()
    if not 2<=len(args.photos)<=4:
        cli.error('Supply two to four distinct photos')
    try:
        views,_=old.p.predict22.extract(img for _,img in old.p.predict22.predict20.previous.images(args.photos))
        parent,w=m.load()
        out=compare(parent,w,views)
        if args.compare_five and out['v25'] is not None:
            import without_thighs as five
            out['five_region_control']=five_region_check(parent,five.load(),views)
        print(json.dumps(out,allow_nan=False,indent=2))
    except (ValueError,OSError) as exc:
        cli.error(str(exc))
