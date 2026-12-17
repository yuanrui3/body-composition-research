"""Exploratory standalone and joint fits with the same adult-level held-out targets."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import study, evaluation as ev, observations as obs
from v6.legacy5.core import ridge


def compare(base,features,diameters):
    if (features.shape!=(106,6) or diameters.shape!=(106,9,2) or
            not np.isfinite(features).all() or not np.isfinite(diameters).all()):
        raise ValueError('Need complete shape observations for the matched comparison')
    preds={k:{} for k in ('shape','diameters','v10_refit','joint')}
    for j,((test,_),train) in enumerate(zip(base.held,base.inner,strict=True)):
        if (set(test)&set(train) or any(i%5!=j for i in test) or
                any(i%5==j for i in train) or len(train)<40):
            raise ValueError('Invalid grouped comparison')
        ids=np.array(sorted(train)+sorted(test),int)
        v=np.array([train[i] if i in train else test[i] for i in ids])[:,None]
        m=np.arange(len(ids))<len(train)
        x={'shape':features[ids], 'diameters':diameters[ids].reshape(len(ids),18),
           'v10_refit':v, 'joint':np.column_stack((v,features[ids]))}
        for k,a in x.items():
            p=ridge(a,base.y[ids],m,~m,alpha=.03)
            preds[k].update(zip(ids[~m],p,strict=True))
    if any(set(q)!=set(base.front) for q in preds.values()):
        raise ValueError('Unpaired model comparison')
    result=dict(exploratory=True,range_checks=False,penalty=.03,units='BIA percentage points',
                vs_v10={k:ev._summary(base,v) for k,v in preds.items()})
    result['joint_minus_refit']={}
    for group,flag in ev.stats.GROUPS:
        ids=[i for i in sorted(base.front) if flag is None or base.sex[i]==flag]
        losses={k:abs(np.array([preds[k][i] for i in ids])-base.y[ids]) for k in ('joint','v10_refit')}
        result['joint_minus_refit'][group]=ev.stats.change(losses['joint']-losses['v10_refit'])
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--cache',type=Path,required=True)
    a=p.parse_args()
    data=json.loads(a.cache.read_text())
    obs.validate(data)
    y,sex=ev.trial10.labels(a.source)
    inputs,shapes,_=study.geometry(data,sex)
    base=ev.prepare([r['strong'] for r in data],y,sex)
    results=compare(base,inputs['canonical'],shapes['canonical'])
    study.write(study.OUT/'followup.json',results)
    for k,groups in results['vs_v10'].items():
        print(k,[(g,round(groups[g]['scores']['v13']['mae'],4),groups[g]['change']['ci95']) for g in ('women','all')])
