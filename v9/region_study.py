"""Five-fold, adult-disjoint supplementary-view experiment on the v8 benchmark."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import numpy as np
import regions
import acquire
import bands
import experiment
import fusion
import metrics
import sets

OUT = Path(__file__).resolve().parent/'results'
V8 = experiment.OUT


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def summarize(rows,y):
    report = dict(n=len(rows), contributed=sum(int(r['used']>0) for r in rows),
                  anchors=sum(r['anchors'] for r in rows),partial_views=sum(r['used'] for r in rows),
                  reverted=sum(int(r['reverted']) for r in rows))
    if len(rows)<fusion.MIN_N:
        return report
    owners = [r['i'] for r in rows]
    if len(set(owners))!=len(owners):
        raise ValueError('Expected a single outcome per participant')
    target = y[owners]
    arms = ('baseline','fixed','learned') if 'learned' in rows[0] else ('baseline','fixed')
    values = {k:np.array([r[k] for r in rows]) for k in arms}
    baseline = values['baseline']-target
    mean = np.array([r['mean'] for r in rows])-target
    report['models'] = {k:metrics.stats(v,target) for k,v in values.items()}
    report['delta'] = {k:metrics.delta(v-target,baseline) for k,v in values.items() if k!='baseline'}
    report['vs_mean'] = {k:metrics.delta(v-target,mean) for k,v in values.items()}
    report['folds'] = np.bincount(np.array(owners)%5,minlength=5).tolist()
    return report


def panel(records,y):
    return dict(all=summarize(records,y),supplemented=summarize([r for r in records if r['used']],y))


class Trial:
    def __init__(self,rows,y):
        self.study = experiment.Study(rows,y)
        self.partial = {}
        self.inventory = {}
        for kind in sets.KINDS:
            groups = [[frame[kind] for frame in seq if kind in frame] for seq in rows]
            for i,group in enumerate(groups):
                self.partial[i,kind] = bands.collect(group)
            self.inventory[kind] = dict(
                examined=sum(map(len,groups)),
                incomplete=sum(r['portrait'] is None for g in groups for r in g),
                native=sum(r['native_count']>=2 for g in groups for r in g),
                stable=sum(len(self.partial[i,kind]) for i in self.study.ids))

    def predict(self,fit,ids,weights=None,controls=False):
        s = self.study
        anchor = fit['anchor']
        pred = sets.supported(anchor,s.x,s.contour)
        main, pairs, one, counts = [],[],[],[]
        for kind in sets.KINDS:
            for i in ids:
                ix = np.flatnonzero((s.owner==i)&(s.kind==kind)&pred['ok'])
                extra = bands.trim(self.partial[i,kind],anchor['v7'])
                common = dict(i=int(i),kind=kind,mean=anchor['v7']['intercept'])
                counts.append(dict(**common,n=len(ix),extra=len(extra),
                                   union=int(np.isfinite(extra).any(axis=0).sum()),
                                   lower=bool(np.isfinite(extra[:,3:]).all(1).any())))
                def emit(indices, records):
                    a = bands.joint(s.x[indices],s.q[indices],s.pose[indices],pred['v7'][indices],
                                    extra,fit['models']['joint'],fit['correction'][kind]['joint'],weights)
                    if a is not None:
                        records.append(dict(**common,**a))
                if len(ix)>=2:
                    emit(ix,main)
                    if controls:
                        best = sets.pair_indices(s.q[ix],s.pose[ix])[0]
                        emit(ix[list(best)],pairs)
                if controls and len(ix):
                    j = ix[np.argmax(s.q[ix])]
                    a = bands.one(s.x[j],pred['v7'][j],extra,anchor['v7'])
                    one.append(dict(**common,**a))
        return main,pairs,one,counts

    def fit(self,ids):
        # Every inner baseline, including its own correction, is fit from scratch.
        rows = []
        for j in range(4):
            use = np.arange(len(ids))%4==j
            inner = self.study.calibrated_fit(ids[~use])
            rows.extend(self.predict(inner,ids[use])[0])
        return self.study.calibrated_fit(ids),bands.train(rows,self.study.y)

    def evaluate(self,recorded=None):
        s = self.study
        group = s.ids%5
        output = [[],[],[],[]]
        fit_counts = []
        for fold in range(5):
            fit,weights = self.fit(s.ids[group!=fold])
            fit_counts.append({k:weights[k] for k in ('n','contributors')})
            for bucket,records in zip(output,self.predict(fit,s.ids[group==fold],weights,True),strict=True):
                bucket.extend(records)
        result = {}
        for kind in sets.KINDS:
            main,pairs,one,counts = [[r for r in b if r['kind']==kind] for b in output]
            supported = {r['i'] for r in main}
            coverage = dict(
                **self.inventory[kind],n=len(counts),complete=sum(r['n'] for r in counts),
                extra_in_range=sum(r['extra'] for r in counts),
                people_with_extra=sum(r['extra']>0 for r in counts),
                supported_with_lower_three=sum(r['lower'] and r['i'] in supported for r in counts),
                complete_pair=sum(r['n']>=2 for r in counts),
                one_only=sum(r['n']==1 for r in counts),
                one_with_extra=sum(r['n']==1 and r['extra']>0 for r in counts),
                none=sum(r['n']==0 for r in counts),
                none_full_union=sum(r['n']==0 and r['union']==6 and r['extra']>=2 for r in counts))
            result[kind]=dict(coverage=coverage,session=panel(main,s.y),
                              best_two=panel(pairs,s.y),best_one=panel(one,s.y))
            if recorded is not None:
                result[kind]['posthoc_recorded_sex'] = {
                    key:summarize([r for r in main if recorded[r['i']]==flag],s.y)
                    for flag,key in [(0,'men'),(1,'women')]}
        return result,fit_counts


def save(rows,y,source,out):
    trial = Trial(rows,y)
    s = trial.study
    if ((len(s.ids),s.sampled,s.primary,int(s.training.sum()))!=(106,3476,922,1618)
            or not np.array_equal(s.y,experiment.references(source)[0])):
        raise ValueError('Unexpected cohort')
    data = experiment.studio.cohort(source)
    order = sorted(data,key=lambda k:sha256(('paired3/'+k).encode()).digest())
    recorded = [data[k]['female'] for k in order]
    if not set(recorded) == {0,1}:
        raise ValueError('Unexpected studio labels')
    result,folds = trial.evaluate(recorded)
    previous = json.loads((V8/'experiment.json').read_text())
    for kind in sets.KINDS:
        expected = previous[kind]['joint_supported']
        observed = result[kind]['session']['all']
        if (observed['n']!=expected['n'] or observed['anchors']!=expected['views']
                or observed['folds']!=expected['folds']
                or abs(observed['models']['baseline']['mae']-expected['models']['joint_cal']['mae'])>1e-9):
            raise ValueError('The published v8 result did not reproduce')
    _, final = trial.fit(s.ids)
    final.update(schema='v9-region-1',field_validated=False,research_only=True,
                 v8_sha256=digest(V8/'joint_weights.json'))
    out.mkdir(parents=True,exist_ok=True)
    path = out/'region_weights.json'
    path.write_text(json.dumps(final,indent=2,allow_nan=False)+'\n')
    evidence = dict(schema='v9-studio-1',weights_sha256=digest(path),n=len(s.ids),
                    reference='Tanita MC-980 BIA',field_validated=False,
                    sampled=s.sampled,residual_training=folds,**result)
    (out/'study.json').write_text(json.dumps(evidence,indent=2,allow_nan=False)+'\n')
    print('Verified v8 controls and saved aggregate evidence.')


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--jobs',type=int,default=5)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    save(*acquire.dataset(args.source,args.jobs),args.source,args.out)
