"""Post hoc controls for the elliptical proxy and the original sampling plan."""
import argparse
import json
from pathlib import Path
import numpy as np

from . import study, pairs, anchor, acquire12


def designs(f, s, b):
    return dict(front=f, two_front=(f+b)/2, squared=np.pi*f*f/4,
                front_product=np.pi*f*b/4, ellipse=np.pi*f*s/4)


def evaluate(frames,y,sex):
    views = [pairs.profiles(r) for r in frames]
    ids = np.arange(len(views))
    folds = ids%5
    def draw(seed):
        return pairs.stack([pairs.sample(f,s,i+seed*len(views)) for i,(f,s) in enumerate(views)])
    sampled = draw(0)
    repeated = designs(sampled['one_front'], sampled['side'], sampled['two_front_concat'][:,:,6:])
    pooled = pairs.stack([pairs.pooled(f,s) for f,s in views])
    many = dict(front=pooled['front'], squared=np.pi*pooled['front']**2/4, ellipse=pooled['ellipse'])
    def compare(x):
        return pairs.benchmark(x,y,sex,folds,[('ellipse', k) for k in x if k!='ellipse'])
    def delta(x,split):
        return float(np.abs(pairs.cv(x['front_side'],y,split)[0]-y[:,None]).mean() -
                     np.abs(pairs.cv(x['two_front'],y,split)[0]-y[:,None]).mean())
    def summarize(z):
        return dict(reruns=len(z), side_better=sum(float(a)<0 for a in z),
                    min=float(min(z)), median=float(np.median(z)), max=float(max(z)))
    rng = np.random.default_rng(519)
    primary = json.loads((study.OUT/'study.json').read_text())
    old = primary['random']['untrimmed']['all']['change']['front_side_minus_two_front']['mean']
    if abs(delta(sampled,folds)-old)>1e-10:
        raise ValueError('Original draw failed to replicate')
    return dict(post_hoc=True, units='BIA percentage points',two_images=compare(repeated),
                all_frames=compare(many),
                primary_new_draws=summarize([delta(draw(k),folds) for k in range(1,51)]),
                primary_new_folds=summarize([delta(sampled,rng.permutation(folds)) for _ in range(50)]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--private-cache',required=True,type=Path)
    a=p.parse_args()
    data=json.loads(a.private_cache.read_text())
    acquire12.validate(data)
    result=evaluate([r['frames'] for r in data],*anchor.trial10.labels(a.source))
    study.save(study.OUT/'followup.json',result)
    print(result['primary_new_draws'],result['primary_new_folds'])
    for key in ['two_images','all_frames']:
        r=result[key]['untrimmed']['all']
        print(key,{k:v['mae'] for k,v in r['scores'].items()})
        print({k:(v['mean'],v['ci95']) for k,v in r['change'].items()})
