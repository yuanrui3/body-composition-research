"""Post-hoc diagnostics for v6. Reproduce the held-out fits, never modify the CLI weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import anatomy
import capture
import fusion
import paired
import studio
from core import oof
from evaluate import folds as split
from extract import extract

ROOT = Path(__file__).resolve().parent
MODES = ('photo', 'meta_photo', 'video', 'meta_video')
ALT = ('first', 'best_retained', 'top_three')


def summarize_views(views):
    """Reproduce the production pooling mask and test other summaries on the same people."""
    row, qc = anatomy.pool(views)
    if 'video' not in row:
        return row
    good = [v for v in views if v['accepted']]
    x = np.array([v['widths'] for v in good])
    h = np.array([v['metrics']['torso_px'] for v in good])
    d = np.abs(x - np.median(x, axis=0))
    keep = ((np.median(d, axis=1) <= .075) & (d.max(1) <= .165)
            & (np.abs(h / np.median(h) - 1) <= .17))
    if keep.sum() != qc['retained'] or not np.allclose(np.median(x[keep], axis=0), row['video']):
        raise ValueError('Pooling changed')
    order = sorted(range(len(good)), key=lambda j: -good[j]['quality'])
    ranked = [j for j in order if keep[j]]
    row.update(first=x[0], best_retained=x[ranked[0]], top_three=np.median(x[ranked[:3]], axis=0),
               best_excluded=bool(not keep[order[0]]), retained=len(ranked))
    return row


def thirds(y, p, sort_on):
    """Descriptive bins. Preserve ties and keep these outcomes away from fitting."""
    cuts = np.quantile(sort_on, [1/3, 2/3])
    membership = np.searchsorted(cuts, sort_on, side='left')
    groups = []
    for i in range(3):
        m = membership == i
        if m.sum() < 15:
            groups.append(dict(n=int(m.sum())))
            continue
        e = p[m] - y[m]
        groups.append(dict(n=len(e), measured=float(y[m].mean()), predicted=float(p[m].mean()),
                           bias=float(e.mean()), mae=float(abs(e).mean()), under=int((e < 0).sum())))
    return groups


def errors(y, e):
    p = y + e
    # Calibration slope of observed BIA on held-out prediction, with an intercept.
    def slope(a, b):
        z = a - a.mean(axis=-1, keepdims=True)
        return (z * (b - b.mean(axis=-1, keepdims=True))).sum(axis=-1) / (z*z).sum(axis=-1)
    rng = np.random.default_rng(2309)
    ix = rng.integers(len(e), size=(fusion.REPS, len(e)))
    ci = np.quantile(slope(p[ix], y[ix]), [.025, .975])
    return dict(fusion.score(e), under=int((e < 0).sum()), over=int((e > 0).sum()),
                missed_by_5_or_more=int((abs(e) >= 5).sum()),
                reference_sd=float(y.std(ddof=1)), prediction_sd=float(p.std(ddof=1)),
                calibration_slope=float(slope(p, y)), slope_ci95=ci.tolist(),
                by_reference=thirds(y, p, y), by_prediction=thirds(y, p, p))


def difference(a, b):
    """Candidate and baseline residuals on the same test participants."""
    change = abs(a) - abs(b)
    return dict(n=len(change), better=int((change < 0).sum()), worse=int((change > 0).sum()),
                ties=int((change == 0).sum()), improved_by_2=int((change <= -2).sum()),
                worsened_by_2=int((change >= 2).sum()), candidate_mae=float(abs(a).mean()),
                baseline_mae=float(abs(b).mean()), delta=fusion.interval(change))


def audit(cohort, views, old):
    if len(cohort) != 106 or set(cohort) != set(views):
        raise ValueError('Incomplete matched cohort')
    keys = sorted(cohort, key=lambda k: hashlib.sha256(('paired3/'+k).encode()).digest())
    folds = np.arange(len(keys)) % 5
    np.testing.assert_array_equal(folds, split(keys))
    rows = {k: summarize_views(views[k]) for k in keys}
    y, blocks = paired._inputs(cohort, rows, keys)
    x, _ = paired._protocol(blocks)
    for name in ALT:
        x[name] = np.array([rows[k].get(name, [np.nan]*6) for k in keys])
    valid = {k: np.isfinite(t).all(1) for k, t in x.items()}
    accepted = [r for r in rows.values() if 'video' in r]
    audit = dict(reference=old['reference_method'], matched=len(keys), models={}, contrasts={},
                 video=dict(n=len(accepted), best_excluded=sum(r['best_excluded'] for r in accepted),
                            median_retained=float(np.median([r['retained'] for r in accepted]))))
    for name in MODES:
        m = valid[name]
        e, keep, counts = paired._held_out(x[name][m], y[m], folds[m])
        ref = old['models'][name]
        if counts != ref['support_rejections'] or np.bincount(folds[m]).tolist() != ref['folds']:
            raise ValueError('Fold assignments or gate results changed')
        model = audit['models'][name] = dict(eligible=errors(y[m], e), supported=errors(y[m][keep], e[keep]))
        for which, key in [('eligible','cv'), ('supported','supported_cv')]:
            actual, expected = model[which], ref[key]
            np.testing.assert_allclose([actual['n'], actual['mae'], actual['p90'], actual['bias']['mean']],
                                       [expected['n'], expected['mae'], expected['p90'], expected['bias']['mean']],
                                       rtol=0, atol=1e-9)
    pairs = [('meta_photo', 'photo'), ('meta_video', 'video'), ('video', 'photo'),
             ('meta_video', 'meta_photo'), ('meta_photo', 'meta'), ('meta_video', 'meta'),
             ('photo', 'first'), ('video', 'first'), ('video', 'best_retained'),
             ('top_three', 'video'), ('top_three', 'photo')]
    extra_splits = [split(keys, 'sensitivity4/%d/' % j) for j in range(50)]
    for a, b in pairs:
        m = valid[a] & valid[b]
        xa, xb, t = x[a][m], x[b][m], y[m]
        ea, sa, _ = paired._held_out(xa, t, folds[m])
        eb, sb, _ = paired._held_out(xb, t, folds[m])
        common = sa & sb
        label = a+' vs '+b
        rec = audit['contrasts'][label] = dict(eligible=difference(ea, eb),
                                                supported=difference(ea[common], eb[common]))
        if label in old['comparisons']:
            for result, key in [(rec['eligible'],None), (rec['supported'],'supported_common')]:
                expected = old['comparisons'][label]
                if key:
                    expected = expected[key]
                np.testing.assert_allclose([result['n'], result['delta']['mean']],
                                           [expected['n'], expected['delta_mae']['mean']],
                                           rtol=0, atol=1e-9)
        # Vary fold assignment on all 106 first, then subset to common eligible people.
        changes = [float(np.mean(abs(oof(xa, t, g[m])-t) - abs(oof(xb, t, g[m])-t)))
                   for g in extra_splits]
        rec.update(lower_mae_splits=sum(d < 0 for d in changes), median_delta_50=float(np.median(changes)))
    return audit


def run(source, jobs):
    old = json.loads((ROOT/'results/evidence.json').read_text())
    for name, digest in old['implementation']['sha256'].items():
        if capture.digest(ROOT/name) != digest:
            raise ValueError('Study pipeline changed')
    with TemporaryDirectory(prefix='v6-audit-') as tmp:
        cache = Path(tmp)
        extract(source/'Movement_NoFace.rar', cache/'movies')
        capture.run(source, cache, jobs)
        data = studio.cohort(source)
        views = {item[0]: [anatomy.assess(obs) for obs in capture.read(item)]
                 for item in studio.listing(cache, source) if item[0] in data}
        return audit(data, views, old)


if __name__ == '__main__':
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('--jobs', type=int, default=3)
    p.add_argument('--out', type=Path, required=True)
    opts = p.parse_args()
    report = run(opts.source, opts.jobs)
    with opts.out.open('x') as output:
        output.write(json.dumps(report, indent=2, allow_nan=False)+'\n')
