"""Reproduce v9 and test additional hip and thigh measurements within its five folds."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import capture
import analysis10 as stats
import extension
import region_study as v9
import sets

HERE = Path(__file__).resolve().parent
OUT = HERE/'results'
SCHEMA = 'v10-lower-1'


def labels(source):
    cohort = capture.studio.cohort(source)
    names = sorted(cohort, key=lambda k: sha256(('paired3/'+k).encode()).digest())
    sex = np.array([cohort[k]['female'] for k in names])
    if len(sex) != 106 or set(sex) != {0, 1} or sex.sum() != 51:
        raise ValueError('Unexpected studio metadata')
    return np.array([cohort[k]['fat'] for k in names]), sex


class Trial:
    def __init__(self, rows, y):
        self.base = v9.Trial(rows, y)
        self.s = self.base.study
        self.rows = [r for seq in rows for frame in seq for r in frame.values() if r['portrait'] is not None]
        if (len(rows) != 106 or self.s.sampled != 3476 or len(self.rows) != len(self.s.x)
                or not np.array_equal(self.s.profile, [r['portrait'] for r in self.rows])):
            raise ValueError('Unexpected studio frame order')

    def predict(self, train, test, pairs=False):
        if len(np.intersect1d(train, test)):
            raise ValueError('Test leakage')
        fit, weights = self.base.fit(train)
        main, pair = self.base.predict(fit, test, weights, controls=pairs)[:2]
        s = self.s
        scores = sets.supported(fit['anchor'], s.x, s.contour)
        ok = scores['ok']
        outputs = {}
        for name, records in [('all', main), ('pair', pair)]:
            out = outputs[name] = {k: [] for k in sets.KINDS}
            for r in records:
                i, kind = r['i'], r['kind']
                ix = np.flatnonzero(ok & (s.owner == i) & (s.kind == kind))
                if name == 'pair':
                    ix = ix[list(sets.pair_indices(s.q[ix], s.pose[ix])[0])]
                if len(ix) != r['anchors']:
                    raise ValueError('Mismatch with v9 anchors')
                lower = extension.pool([self.rows[j] for j in ix])
                out[kind].append(dict(i=i, baseline=r['learned'], **lower))
        if pairs:
            outputs['first_two'] = {k: [] for k in sets.KINDS}
            for kind, out in outputs['first_two'].items():
                for i in test:
                    # Choose before numerical checks. No substitute view, later evidence or partials.
                    ix = np.flatnonzero((s.owner == i) & (s.kind == kind))[:2]
                    if len(ix) != 2 or not ok[ix].all():
                        continue
                    pair_result = v9.bands.joint(s.x[ix], s.q[ix], s.pose[ix], scores['v7'][ix],
                                                 np.empty((0, 6)), fit['models']['joint'],
                                                 fit['correction'][kind]['joint'], weights)
                    if pair_result is not None:
                        lower = extension.pool([self.rows[j] for j in ix])
                        out.append(dict(i=i, baseline=pair_result['learned'], **lower))
        return outputs, fit['models']['joint']['reference_range']

    def models(self, train):
        inner = {k: [] for k in sets.KINDS}
        for j in range(4):
            hold = np.arange(len(train)) % 4 == j
            outputs, _ = self.predict(train[~hold], train[hold])
            for k in sets.KINDS:
                inner[k].extend(outputs['all'][k])
        return {k: {label: extension.train(records, self.s.y, regions)
                    for label, regions in [('both', ('hip','thigh')), ('hip', ('hip',)), ('thigh', ('thigh',))]}
                for k, records in inner.items()}

    def evaluate(self):
        ids = self.s.ids
        records = {k: dict(all=[], pair=[], first_two=[]) for k in sets.KINDS}
        training = []
        for f in range(5):
            train, test = ids[ids % 5 != f], ids[ids % 5 == f]
            models = self.models(train)
            output, bounds = self.predict(train, test, True)
            training.append({k: {b: a['n'] for b, a in v['both']['blocks'].items()} for k, v in models.items()})
            for panel, by_kind in output.items():
                for kind, rows in by_kind.items():
                    for row in rows:
                        pred = dict(v9=row['baseline'])
                        for name, model in models[kind].items():
                            pred[name], used = extension.apply(model, row['x'], pred['v9'], bounds)
                            if name == 'both':
                                row['used'] = used
                        pred['single_lower'], row['single_used'] = extension.apply(
                            models[kind]['both'], row['single'], pred['v9'], bounds)
                        records[kind][panel].append(dict(**row, pred=pred))
            print('Tested held-out fold', f+1, flush=True)
        return records, training


def verify(report, old, framed):
    for a, b in [('all', 'session'), ('pair', 'best_two')]:
        now = report[a]['supported']['all']
        expected = old[framed][b]['all']
        if now['n'] != expected['n'] or any(abs(now['scores']['v9'][k]-expected['models']['learned'][k]) > 1e-9
                                             for k in ['mae', 'bias']):
            raise ValueError('Failed to reproduce v9 paired baseline')


def save(rows, source, out=OUT):
    y, sex = labels(source)
    trial = Trial(rows, y)
    records, training = trial.evaluate()
    old = json.loads((v9.OUT/'study.json').read_text())
    evidence = dict(schema=SCHEMA, reference=old['reference'], field_validated=False,
                    sampled=trial.s.sampled, adults=len(y), training=training,
                    primary='full/all/supported/women/change/both_minus_v9', bootstrap=stats.N_RESAMPLES)
    for kind, panels in records.items():
        groups = [[f[kind] for f in seq if kind in f] for seq in rows]
        evidence[kind] = {p: stats.matched(r, y, sex) for p, r in panels.items()}
        verify(evidence[kind], old, kind)
        evidence[kind]['restricted'] = stats.restricted(groups, y, sex)
    final = trial.models(trial.s.ids)
    artifact = dict(schema=SCHEMA, fields=extension.FIELDS, reference=old['reference'],
                    research_only=True, field_validated=False, penalty=extension.PENALTY,
                    v9_sha256=v9.digest(v9.OUT/'region_weights.json'),
                    models={k: v['both'] for k, v in final.items()})
    out.mkdir(exist_ok=True, parents=True)
    path = out/'weights.json'
    path.write_text(json.dumps(artifact, allow_nan=False, indent=2)+'\n')
    evidence['weights_sha256'] = v9.digest(path)
    (out/'study.json').write_text(json.dumps(evidence, allow_nan=False, indent=2)+'\n')
    print('Verified v9 controls. Saved aggregate v10 results and research weights.')


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--jobs', type=int, default=5)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    save(capture.dataset(args.source, args.jobs), args.source, args.out)
