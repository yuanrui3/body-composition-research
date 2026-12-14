"""Person-disjoint shoulder study, paired v7 comparison, and unlabelled field audit."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

from prepare import ROOT
from shoulders import FIELDS
from measure import windows_names
import fusion
import hybrid
import portrait_study
import silhouette
import studio

HERE = Path(__file__).resolve().parent
import collect
TRAIN = ('primary', 'shorter', 'portrait')
VIEWS = windows_names()


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def labels(source):
    data = studio.cohort(source)
    ids = sorted(data, key=lambda k: sha256(('paired3/'+k).encode()).digest())
    y = np.asarray([data[i]['fat'] for i in ids])
    female = np.asarray([data[i]['female'] for i in ids], bool)
    if len(ids) != 106 or female.sum() != 51 or not np.isfinite(y).all():
        raise ValueError('Unexpected cohort')
    return y, female


def reference_predictions(frames, y, test_views):
    """Refit the frozen v7 procedure inside each original person fold."""
    samples = [(i, kind, r) for i, seq in enumerate(frames) for f in seq
               for kind, r in f.items() if f['full']['primary'] and r['portrait'] is not None]
    owner, kind, records = zip(*samples)
    if len(samples) != 1618 or any(r['contour'] is None for r in records):
        raise ValueError('v7 training geometry changed')
    owner, kind = np.asarray(owner), np.asarray(kind)
    encoder = silhouette.load()
    p = np.array([r['portrait'] for r in records])
    c = np.array([r['contour'] for r in records])
    x = hybrid.design(p, c, encoder)
    ref = load(ROOT/'v7/results/study.json')['outer_selections']
    result = {k: np.full(len(y), np.nan) for k in VIEWS}
    for f in range(5):
        train = owner % 5 != f
        params = hybrid.choose(x[train], y, owner[train], kind[train])
        if tuple(ref[f]['v7'][k] for k in ('ridge', 'stability')) != params:
            raise ValueError('v7 tuning mismatch')
        v6 = portrait_study.fit(p[train], y, owner[train], np.ones(train.sum()))
        v7 = hybrid.fit(x[train], y, owner[train], *params)
        for name in VIEWS:
            for i in range(f, len(y), 5):
                test = test_views[i][name]['baseline']
                if test['contour'] is None:
                    continue
                a, b = np.array([test['portrait']]), np.array([test['contour']])
                if (b < c[train].min(0)).any() or (b > c[train].max(0)).any():
                    continue
                _, ok = portrait_study.score(v6, a)
                val, valid = portrait_study.score(v7, hybrid.design(a, b, encoder))
                if ok[0] and valid[0]:
                    result[name][i] = val[0]
    return result


def matrix(rows, name):
    return np.asarray([r[name]['features'] or [np.nan]*len(FIELDS) for r in rows], float)


def train_upper(measured, y, train):
    """Fit with equal total weight per eligible training adult."""
    people = np.tile(np.arange(len(y)), len(TRAIN))
    z = np.vstack([measured[name] for name in TRAIN])
    keep = train[people] & np.isfinite(z).all(1)
    return portrait_study.fit(z[keep], y, people[keep], np.ones(keep.sum()), penalty=.30)


def crossfit(measured, y, folds):
    predictions = {k: np.full(len(y), np.nan) for k in measured}
    const = np.full(len(y), np.nan)
    ns = []
    for fold in range(5):
        test = folds == fold
        model = train_upper(measured, y, ~test)
        const[test] = model['intercept']
        ns.append(int(model['n']))
        for k, x in measured.items():
            ix = np.flatnonzero(test & np.isfinite(x).all(1))
            pred, ok = portrait_study.score(model, x[ix])
            predictions[k][ix[ok]] = pred[ok]
    return predictions, const, ns


def contrast(p, c, y, ix):
    valid = ix & np.isfinite(p) & np.isfinite(c)
    n = int(valid.sum())
    if n < 5:
        return dict(n=n)
    a = p[valid]-y[valid]
    b = c[valid]-y[valid]
    return dict(n=n, mae=float(abs(a).mean()), bias=float(a.mean()),
                comparator_mae=float(abs(b).mean()), comparator_bias=float(b.mean()),
                paired_mae_change=fusion.compare(a,b), improved=int((abs(a)<abs(b)).sum()))


def in_range(x, model):
    return ((x >= model['low']) & (x <= model['high'])).all(-1)


def photo_stats(rows, fit):
    valid = [r for r in rows if r['features'] is not None]
    stable = [r for r in valid if r.get('repeated')]
    inside = [r for r in valid if in_range(np.array(r['features']), fit)]
    return dict(images=len(rows), geometry=len(valid), repeat97=len(stable),
                in_feature_range=len(inside), in_range_and_repeat=sum(bool(r['repeated']) for r in inside),
                reasons=dict(Counter(r['reason'] for r in rows)))


def shift(primary, ara):
    """Discriminate source by 5-fold OOF ridge scores. One row per eligible input."""
    a = primary[np.isfinite(primary).all(1)]
    b = np.array([r['features'] for r in ara if r['features'] is not None])
    out = dict(studio_adults=len(a), field_images=len(b))
    if min(len(a),len(b)) < 10:
        return out
    x = np.vstack([a,b])
    t = np.r_[np.zeros(len(a)), np.ones(len(b))]
    folds = np.r_[np.arange(len(a))%5, np.arange(len(b))%5]
    scores = np.empty(len(t))
    for f in range(5):
        ix = folds != f
        m = portrait_study.fit(x[ix], t, np.flatnonzero(ix), np.ones(ix.sum()), penalty=.3)
        scores[~ix] = fusion.apply(m, x[~ix])
    out['auc'] = float((rankdata(scores)[len(a):].sum()-len(b)*(len(b)+1)/2)/(len(a)*len(b)))
    return out


def evaluate(rows, external, y, women, flags, reference):
    measured = {k:matrix(rows,k) for k in VIEWS}
    n = len(y)
    pred, mean, counts = crossfit(measured, y, np.arange(n)%5)
    fit = train_upper(measured, y, np.ones(n, bool))
    fit.update(fields=FIELDS, research_only=True, field_validated=False, deployed=False,
               target='Tanita MC-980 BIA', penalty=.3)
    groups = dict(all=np.ones(n, bool), women=women, men=~women, hips_below=flags)
    studio_out = {}
    for name in VIEWS:
        base, p = reference[name], pred[name]
        panel = dict(reasons=dict(Counter(r[name]['reason'] for r in rows)))
        for label, keep in groups.items():
            valid = np.isfinite(base)
            panel[label] = dict(offered=int(keep.sum()),
                geometry=int((np.isfinite(measured[name]).all(1) & keep).sum()),
                v7_vs_constant=contrast(base, mean, y, keep),
                shoulder_vs_constant=contrast(p, mean, y, keep),
                common_vs_v7=contrast(p, base, y, keep),
                new_vs_constant=contrast(p, mean, y, keep & ~valid),
                lost_previous=int((keep & valid & ~np.isfinite(p)).sum()))
        studio_out[name] = panel
    if np.isfinite(reference['primary']).any():
        raise ValueError('Repeat splits would need v7 refits')
    # v7 has no valid input on any primary crop, irrespective of its weights.
    rng = np.random.default_rng(1011)
    repeats = []
    for _ in range(30):
        alt, c, _ = crossfit(measured, y, rng.permutation(n)%5)
        use = np.isfinite(alt['primary'])
        if use.any():
            loss = abs(alt['primary'][use]-y[use])
            repeats.append([use.sum(), loss.mean(), (loss-abs(c[use]-y[use])).mean()])
    repeated = dict(splits=30, nonempty=len(repeats))
    if repeats:
        repeated.update(columns=['supported','mae','mae_minus_training_mean'],
                        min_median_max=np.percentile(repeats,[0,50,100],axis=0).tolist(),
                        better=int((np.asarray(repeats)[:,2] < 0).sum()))
    field = {k: photo_stats(r, fit) for k,r in external.items()}
    field.update(development=photo_stats(external['ara'][:150],fit),
                 held_out=photo_stats(external['ara'][150:],fit))
    return dict(training_per_fold=counts, studio=studio_out, field=field,
                source_discrimination=shift(measured['primary'], external['ara']),
                split_sensitivity=repeated), fit


def run(cache, source, jobs):
    y, women = labels(source)
    orig = load(cache/'studio.json')['studio']
    field = load(cache/'external.json')
    mass = load(cache/'mass.json')
    flags = np.array([r['hips_below'] for r in orig], bool)
    variants = dict(connected=(orig,field), area=(mass.pop('studio'),mass))
    frames, old_y = collect.dataset(source, jobs)
    np.testing.assert_allclose(y,old_y, atol=1e-10, rtol=0)
    for k in ['primary','shorter','shadow','first','displaced']:
        if any(row[k]['baseline']['contour'] is not None for row in orig):
            raise ValueError('Unexpected v7 support in cropped or negative controls')
    ref = reference_predictions(frames, y, orig)
    report = dict(reference='Tanita MC-980 BIA', offered=len(y), field_validated=False,
                  hips_below=int(flags.sum()), hips_below_shorter=sum(r['hips_below_shorter'] for r in orig),
                  original_ara_torso=sum(r['baseline']['portrait'] is not None for r in field['ara']),
                  units='percentage points', constant='Mean of each training fold’s supported upper-model adults')
    for name, (rows, photos) in variants.items():
        if len(rows)!=len(y):
            raise ValueError('Incomplete primary inputs')
        result, weights = evaluate(rows, photos, y, women, flags, ref)
        report[name] = result
        save(HERE/(name+'_weights.json'), weights)
        print(name, result['studio']['primary']['all'], flush=True)
    save(HERE/'results.json',report)


if __name__ == '__main__':
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('source',type=Path)
    p.add_argument('--jobs', type=int, default=3)
    args=p.parse_args()
    run(args.cache,args.source,args.jobs)
