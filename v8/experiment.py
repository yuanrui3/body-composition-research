"""Evaluate the three v8 experiments with all splitting done by adult."""
import argparse
import json
import os
from pathlib import Path
from hashlib import sha256

import numpy as np

import cohort
import views
import bodym
import pooling
import sets
import uncertainty
import fusion
import hybrid
import portrait
import portrait_study
import silhouette
import studio

HERE = Path(__file__).resolve().parent
OUT = HERE/'results'
LEVEL = .90
N_CAL = 26
CAL_KEYS = ('v7', 'joint', 'v6')  # v6 is an additional control on identical views.


def references(source):
    data = studio.cohort(source)
    order = sorted(data, key=lambda k: sha256(('paired3/'+k).encode()).digest())
    records = [data[k] for k in order]
    return (np.array([r['fat'] for r in records]),
            np.array([[r[k]/r['h'] for k in ('waist', 'hip', 'chest')] for r in records]))


def split_interval(ids, seed):
    """Fix the split before inspecting outcome values or eligibility."""
    order = np.random.default_rng(7600+seed).permutation(ids)
    return np.sort(order[N_CAL:]), np.sort(order[:N_CAL])


class Study:
    def __init__(self, rows, y):
        self.y = np.asarray(y, float)
        self.ids = np.arange(len(self.y))
        self.cache = {}
        self.sessions = {}
        self.sampled = sum(map(len, rows))
        self.primary = sum(int(f['full']['primary']) for r in rows for f in r if f)
        entries = [(i, kind, frame['full']['primary'], item)
                   for i, frames in enumerate(rows) for frame in frames
                   for kind, item in frame.items() if item['portrait'] is not None]
        if any(r['contour'] is None for _, _, _, r in entries):
            raise ValueError('Cannot reproduce original complete-view benchmark')
        owner, kind, primary, items = zip(*entries)
        self.owner, self.kind, self.training = map(np.asarray, (owner, kind, primary))
        self.q = np.array([r['technical'] for r in items])
        self.pose = np.array([r['pose'] for r in items])
        self.contour = np.array([r['contour'] for r in items])
        self.profile = np.array([r['portrait'] for r in items])
        self.anatomy = bodym.encode(bodym.load(), self.contour)
        if tuple(bodym.FIELDS) != ('waist_per_height', 'hip_per_height', 'chest_per_height'):
            raise ValueError('Unknown anatomical targets')
        h = hybrid.design(self.profile, self.contour, silhouette.load())
        self.x = np.c_[h, self.anatomy]
        for key in sets.KINDS:
            for i in self.ids:
                ix = np.flatnonzero((self.owner == i) & (self.kind == key))
                if len(ix) >= 2:
                    self.sessions[i, key] = ix
        self.prepare()

    def design(self, ix):
        key = tuple(ix)
        if key not in self.cache:
            self.cache[key] = sets.designs(self.x[ix], self.q[ix], self.pose[ix])
        return self.cache[key]

    def prepare(self):
        """One vote per person, split evenly between available framings and unique sets."""
        owner, design, mass = [], [], []
        for (i, kind), ix in self.sessions.items():
            a,b = sets.pair_indices(self.q[ix], self.pose[ix])
            groups = sorted({tuple(ix), tuple(ix[list(a)]), tuple(ix[list(b)]), (ix[0],ix[-1])})
            for g in groups:
                owner.append(i)
                design.append(self.design(np.array(g)))
                mass.append(1./len(groups))
        self.set_ids = np.array(owner)
        self.mass = np.array(mass)
        self.set_x = {key: np.stack([row[key] for row in design]) for key in design[0]}

    def fit(self, ids, *, complete=False):
        """Set training uses geometry before numerical filters, irrespective of BIA."""
        train = np.isin(self.owner, ids) & self.training
        anchor = sets.fit_anchor(self.x, self.contour, self.y, self.owner, self.kind, train)
        use = np.isin(self.set_ids, ids)
        fits = {k: portrait_study.fit(x[use], self.y, self.set_ids[use], self.mass[use],
                                      penalty=sets.RIDGE)
                for k, x in self.set_x.items() if complete or k == 'joint'}
        return dict(anchor=anchor, models=fits)

    def predict(self, fit, ids, *, pair_test=False):
        anchor, models = fit['anchor'], fit['models']
        pred = sets.supported(anchor, self.x, self.contour)
        out = []
        for key in sets.KINDS:
            for i in ids:
                raw = self.sessions.get((i, key))
                if raw is None:
                    continue
                ix = raw[pred['ok'][raw]]
                if len(ix) < 2:
                    continue
                q, pose, h, a = self.q[ix], self.pose[ix], pred['v7'][ix], pred['anatomy'][ix]
                features = self.design(ix)
                scores = sets.group_prediction(models, features, q, pose, h, a)
                scores['v6'] = float(pred['v6'][ix].mean())
                scores['training_mean'] = anchor['v7']['intercept']
                sv = dict(i=int(i), kind=key, n=len(ix), scores=scores,
                          v7_views=h, anatomy_views=a, anatomy_ok=pred['anatomy_ok'][ix],
                          diagnostics=sets.diagnostics(q, pose, h),
                          ok=sets.accepts(models['joint'], features['joint'], scores['joint']))
                if pair_test and len(ix) >= 3:
                    best, diverse = sets.pair_indices(q, pose)
                    pairs = {}
                    for name, p in [('best', best), ('diverse', diverse)]:
                        pairs[name+'_v7'] = float(h[list(p)].mean())
                        fx = self.design(ix[list(p)])['joint']
                        pairs[name+'_joint'] = float(fusion.apply(models['joint'], fx))
                    sv.update(pairs=pairs, changed=best != diverse)
                out.append(sv)
        return out

    def calibrators(self, ids):
        inner = []
        for j in range(4):
            which = np.arange(len(ids)) % 4 == j
            inner.extend(self.predict(self.fit(ids[~which]), ids[which]))
        return {kind: {key: self._correction(inner, kind, key) for key in CAL_KEYS}
                for kind in sets.KINDS}

    def _correction(self, inner, kind, key):
        rows = [r for r in inner if r['kind'] == kind and (key != 'joint' or r['ok'])]
        if len(rows) != len({r['i'] for r in rows}):
            raise ValueError('Repeated calibration participant')
        return uncertainty.fit([r['scores'][key] for r in rows],
                               self.y[[r['i'] for r in rows]], [r['diagnostics'] for r in rows])

    def corrected(self, fit, ids, *, pair_test=False):
        rows = self.predict(fit, ids, pair_test=pair_test)
        lo, hi = fit['models']['joint']['reference_range']
        for r in rows:
            for key in CAL_KEYS:
                a, scale = uncertainty.predict(fit['correction'][r['kind']][key],
                                               [r['scores'][key]], [r['diagnostics']])
                r['scores'][key+'_cal'] = float(a[0])
                if key == 'joint':
                    r['scale'] = float(scale[0])
                    r['eligible'] = bool(r['ok'] and lo <= a[0] <= hi)
                elif key == 'v7':
                    low, high = fit['anchor'][key]['reference_range']
                    r['v7_cal_ok'] = bool(low <= a[0] <= high)
        return rows

    def calibrated_fit(self, ids, *, complete=False):
        fit = self.fit(ids, complete=complete)
        fit['correction'] = self.calibrators(ids)
        return fit

    def interval_fit(self, ids, seed):
        proper, cal = split_interval(ids, seed)
        fit = self.calibrated_fit(proper)
        records = self.corrected(fit, cal)
        fit['intervals'] = {}
        for kind in sets.KINDS:
            use = [r for r in records if r['kind'] == kind and r['eligible']]
            radii = uncertainty.radii(self.y[[r['i'] for r in use]],
                                      [r['scores']['joint_cal'] for r in use],
                                      [r['scale'] for r in use], level=LEVEL)
            fit['intervals'][kind] = dict(n=len(use), level=LEVEL, **radii)
        return fit

    def evaluate(self):
        rows, intervals, splits = [], [], []
        for fold in range(5):
            test = self.ids[self.ids%5 == fold]
            train = self.ids[self.ids%5 != fold]
            fit = self.calibrated_fit(train, complete=True)
            rows.extend(self.corrected(fit, test, pair_test=True))
            independent = self.interval_fit(train, fold)
            sample = self.corrected(independent, test)
            for r in sample:
                if r['eligible']:
                    radii = independent['intervals'][r['kind']]
                    r['constant'], r['adaptive'] = radii['constant'], radii['adaptive']*r['scale']
                intervals.append(r)
            splits.append(dict(train=len(train), test=len(test), proper=len(train)-N_CAL,
                               set_adults=fit['models']['joint']['n'],
                               interval_calibration={k: r['n'] for k, r in independent['intervals'].items()}))
            print('Completed evaluation fold', fold+1, flush=True)
        return rows, intervals, splits


def verify_anchor(study, fit, report):
    """Check complete-data fits and out-of-fold metrics against the frozen release."""
    v6 = portrait.load(portrait.WEIGHTS)
    v7, _ = hybrid.load()
    for name, expected in [('v6',v6),('v7',v7)]:
        if any(not np.allclose(expected[k],v,atol=1e-9,rtol=0)
               for k,v in fit['anchor'][name].items()):
            raise ValueError('Published training fit did not reproduce')
    original = json.loads((hybrid.HERE/'results'/'study.json').read_text())
    for key in sets.KINDS:
        expected = original['conditions'][key]['common_support']
        actual = report[key]['v7_eligible']
        if (any(expected[k] != actual[k] for k in ('n','views','folds')) or
                abs(expected['models']['v7']['session_mae']-actual['models']['v7']['mae'])>1e-9 or
                abs(expected['models']['v7']['single_mae']-report[key]['per_view']['v7'])>1e-9):
            raise ValueError('Held-out v7 comparisons did not reproduce')


def save(rows, y, source, out, *, sensitivity_checks=False):
    import metrics
    ref, body = references(source)
    s = Study(rows, y)
    if ((len(s.ids),s.sampled,s.primary,int(s.training.sum()))!=(106,3476,922,1618) or
            not np.array_equal(s.y,ref)):
        raise ValueError('Studio benchmark or order changed')
    repeated, intervals, splits = s.evaluate()
    report = dict(protocol='v8-studio-1', reference='Tanita MC-980 BIA', field_validated=False,
                  n=len(y), sampled=s.sampled, primary=s.primary, training_views=int(s.training.sum()),
                  folds=splits, set_penalty=sets.RIDGE, shape_sha256=hybrid.digest(bodym.WEIGHTS),
                  release_sha256=hybrid.digest(hybrid.WEIGHTS))
    for kind in sets.KINDS:
        group = [r for r in repeated if r['kind']==kind]
        report[kind] = dict(
            transfer=metrics.transfer(s, body, kind, bodym.FIELDS),
            per_view=metrics.singles(group,s.y,False),
            per_view_in_range=metrics.singles(group,s.y,True),
            v7_eligible=metrics.panel(group,s.y),
            v7_cal_supported=metrics.panel([r for r in group if r['v7_cal_ok']],s.y),
            joint_supported=metrics.panel([r for r in group if r['eligible']],s.y),
            pairs=metrics.pair_selection(group,s.y),
            intervals=metrics.intervals([r for r in intervals if r['kind']==kind],s.y,LEVEL))
    final = s.calibrated_fit(s.ids)
    verify_anchor(s,final,report)
    calibration = s.interval_fit(s.ids,5)
    evidence = {k:report[k]['joint_supported'] for k in sets.KINDS}
    model = dict(schema='v8-joint-1', fields=list(pooling.fields((*hybrid.FIELDS,*bodym.FIELDS))),
                 research_only=True, field_validated=False, reference=report['reference'],
                 v7_sha256=report['release_sha256'], bodym_sha256=report['shape_sha256'],
                 joint=final['models']['joint'], correction=final['correction'],
                 validation={k:dict(n=v['n'], raw_upper=v['delta']['joint-training_mean']['ci95'][1],
                                    corrected_upper=v['delta']['joint_cal-training_mean']['ci95'][1],
                                    mae=v['models']['joint_cal']['mae'])
                             for k,v in evidence.items() if v['n']>=fusion.MIN_N})
    out.mkdir(mode=0o700,parents=True,exist_ok=True)
    def write(name, data):
        path = out/(name+'.json')
        path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
        return hybrid.digest(path)
    report['joint_sha256'] = write('joint_weights',model)
    report['interval_sha256'] = write('interval_fit', dict(
        schema='v8-studio-interval-1', field_validated=False, research_only=True,
        bodym_sha256=model['bodym_sha256'], silhouette_sha256=hybrid.digest(silhouette.WEIGHTS),
        **calibration))
    write('experiment',report)
    print('Reproduced v7. Wrote aggregate evidence and separate point and interval fits.')
    if sensitivity_checks:
        import sensitivity
        write('sensitivity',sensitivity.checks(s,body))


if __name__ == '__main__':
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--sensitivity', action='store_true', help='Also run the post-hoc diagnostics')
    args = p.parse_args()
    save(*cohort.dataset(args.source,args.jobs),args.source,args.out,
         sensitivity_checks=args.sensitivity)
