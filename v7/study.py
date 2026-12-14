"""Train the BIA layer and evaluate v7 vs the exact v6 portrait fit by held-out adult."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import cv2
import numpy as np

import collect
import hybrid
import angles_study
import fusion
import paired
import portrait
import portrait_study


def compare(mask, people, targets, predictions):
    """Average losses within adults before comparing them, one framing at a time."""
    groups = [np.flatnonzero(mask & (people == i)) for i in np.unique(people[mask])]
    groups = [g for g in groups if len(g) >= 2]
    out = dict(n=len(groups), views=sum(map(len, groups)), pairs=sum(len(g)*(len(g)-1)//2 for g in groups))
    if len(groups) < fusion.MIN_N:
        return out
    ids = np.array([people[g[0]] for g in groups])
    y = targets[ids]
    out['folds'] = np.bincount(ids % 5, minlength=5).tolist()
    thirds = np.searchsorted(np.quantile(y, [1/3, 2/3]), y)
    losses, out['models'], out['v7_minus'] = {}, {}, {}
    for name, pred in predictions.items():
        views = [pred[ix] for ix in groups]
        if not all(np.isfinite(a).all() for a in views):
            raise ValueError('Missing paired prediction')
        errors = np.array([a.mean() for a in views])-y
        singles = np.array([abs(a-t).mean() for a, t in zip(views, y)])
        gaps, pair_errors = [], []
        for a, t in zip(views, y):
            i, j = np.triu_indices(len(a), 1)
            gaps.append(abs(a[i]-a[j]).mean())
            pair_errors.append(abs((a[i]+a[j])/2-t).mean())
        losses[name] = dict(single_mae=singles, session_mae=abs(errors),
                            gap=np.array(gaps), pair_mae=np.array(pair_errors))
        out['models'][name] = dict(
            **{k: float(v.mean()) for k, v in losses[name].items()},
            pair_minus_single=fusion.interval(losses[name]['pair_mae']-singles),
            session_minus_single=fusion.interval(abs(errors)-singles),
            session_bias=float(errors.mean()), p90_session_error=float(np.quantile(abs(errors), .90)),
            session_bias_by_reference_third={
                label: float(errors[thirds == j].mean())
                for j, label in enumerate(('low', 'mid', 'high')) if (thirds == j).sum() >= 15})
    for name in predictions:
        if name == 'v7':
            continue
        delta = {k: a-losses[name][k] for k, a in losses['v7'].items()}
        out['v7_minus'][name] = dict(
            **{k: fusion.interval(v) for k, v in delta.items()},
            better=int((delta['session_mae'] < -1e-10).sum()),
            worse=int((delta['session_mae'] > 1e-10).sum()))
    return out


def _tuned(x, y, people, kind, train):
    options = hybrid.choose(x[train], y, people[train], kind[train])
    return hybrid.fit(x[train], y, people[train], *options)


def _contour_support(m, contour):
    m.update(contour_low=contour.min(0).tolist(), contour_high=contour.max(0).tolist())


def cross_fit(features, y, owner, kind, training, base, base_ok):
    """Fold-specific predictions for identical held-out photos. Never mix adults across folds."""
    contour = features['raw'][:, len(portrait.FIELDS):]
    output = {key: np.full(len(owner), np.nan)
              for key in (*features, 'training_mean', 'matched_anatomy')}
    output['v6'] = base
    support = np.zeros(len(owner), bool)
    selections = []
    for fold in range(5):
        test = owner % 5 == fold
        train = training & ~test
        chosen = {}
        for key, x in features.items():
            model = _tuned(x, y, owner, kind, train)
            pred, valid = portrait_study.score(model, x[test])
            output[key][test] = pred
            chosen[key] = dict(ridge=model['ridge'], stability=model['stability'])
            if key == 'v7':
                # Diagnostic ablation. Hold the chosen v7 regularization fixed,
                # refit without the four silhouette features, never select on this result.
                anatomy = x[:, :len(portrait.FIELDS)]
                control = hybrid.fit(anatomy[train], y, owner[train], **chosen[key])
                output['matched_anatomy'][test] = fusion.apply(control, anatomy[test])
                _contour_support(model, contour[train])
                output['training_mean'][test] = model['intercept']
                support[test] = (valid & base_ok[test]
                                 & (contour[test] >= model['contour_low']).all(1)
                                 & (contour[test] <= model['contour_high']).all(1))
        selections.append(chosen)
    return output, support, selections


def evaluate(rows, y, encoder_path=None):
    import silhouette
    encoder_path = silhouette.WEIGHTS if encoder_path is None else Path(encoder_path)
    encoder = silhouette.load(encoder_path)
    sampled = sum(map(len, rows))
    primary = sum(f['full']['primary'] for seq in rows for f in seq if 'full' in f)
    if (len(rows), len(y), sampled, primary) != (106, 106, 3476, 922):
        raise ValueError('Unexpected studio benchmark')
    entries = [(i, k, f['full']['primary'], v) for i, frames in enumerate(rows)
               for f in frames for k, v in f.items() if v['portrait'] is not None]
    owner, kind, trainable, records = zip(*entries)
    owner, kind, trainable = map(np.asarray, (owner, kind, trainable))
    x = np.array([row['portrait'] for row in records])
    p, valid, _, _, fitted = angles_study.predictions(x, owner, y, trainable)
    installed = portrait.load(portrait.WEIGHTS)
    if any(not np.allclose(installed[k], val, atol=1e-9, rtol=0) for k, val in fitted.items()):
        raise ValueError('Original 1618-view v6 model did not reproduce')
    keep = np.array([r['contour'] is not None for r in records])
    contours = np.array([r['contour'] for r in records if r['contour'] is not None])
    h = hybrid.design(x[keep], contours, encoder)
    features = dict(anatomy=x[keep], raw=np.c_[x[keep], contours], v7=h)
    people, framing, training = owner[keep], kind[keep], trainable[keep]
    pred, support, choices = cross_fit(features, y, people, framing, training, p[keep], valid[keep])
    results = {}
    for name in ('crop', 'full'):
        ix = framing == name
        eligible_v6 = (kind == name) & valid
        counts = np.bincount(owner[eligible_v6], minlength=len(y))
        results[name] = dict(
            v6_supported_views=int(eligible_v6.sum()), v6_repeated_adults=int((counts >= 2).sum()),
            v7_supported_views=int((ix & support).sum()),
            all_measurable=compare(ix, people, y, pred),
            common_support=compare(ix & support, people, y, pred))
    report = dict(**paired.SOURCE, participants=len(y), sampled=sampled, original_frames=primary,
                  v6_training_views=fitted['views'], v7_training_views=int(training.sum()),
                  v7_training_adults=len(np.unique(people[training])), conditions=results,
                  outer_selections=choices, field_validated=False,
                  encoder_sha256=hybrid.digest(encoder_path),
                  protocol='Paired3 five adult folds, four inner folds. Repeated frames within one '
                           'framing. Errors and gaps in percentage points. Negative changes favor v7.')
    summary = results['crop']['common_support']
    # An exploratory output requires evidence over the training mean. Superiority over
    # v6 is a separate paired question and does not determine whether a study may run.
    if (summary['n'] < fusion.MIN_N or min(summary['folds']) == 0 or
            any(summary['v7_minus']['training_mean'][metric]['ci95'][1] >= 0
                for metric in ('single_mae', 'session_mae'))):
        raise ValueError('Insufficient evidence over a constant for exploratory scores')
    cv = summary['models']
    model = _tuned(h, y, people, framing, training)
    control = hybrid.fit(h[training, :len(portrait.FIELDS)], y, people[training],
                         model['ridge'], model['stability'])
    if (control['views'] != fitted['views'] or
            any(not np.allclose(control[k], fitted[k]) for k in ('center', 'scale', 'intercept'))):
        raise ValueError('Ablation requires an identical v6 training sample')
    report['matched_anatomy'] = dict(ridge=model['ridge'], stability=model['stability'],
                                     coef=control['coef'], scaling='v6 portrait', diagnostic_only=True)
    _contour_support(model, contours[training])
    model.update(**paired.SOURCE, fields=list(hybrid.FIELDS), schema=hybrid.SCHEMA,
                 research_only=True, field_validated=False, session_validated_in_studio=True,
                 portrait_sha256=hybrid.digest(portrait.WEIGHTS), encoder_sha256=report['encoder_sha256'],
                 validation=dict(n=summary['n'], mae_pp=cv['v7']['session_mae'],
                                 p90_pp=cv['v7']['p90_session_error'],
                                 training_mean_mae_pp=cv['training_mean']['session_mae'],
                                 single_training_mean_delta_upper=summary['v7_minus']['training_mean']
                                 ['single_mae']['ci95'][1],
                                 training_mean_delta_upper=summary['v7_minus']['training_mean']
                                 ['session_mae']['ci95'][1]))
    return report, model


def save(out, rows, y, encoder_path=None):
    report, model = evaluate(rows, y, encoder_path)
    out.mkdir(parents=True, exist_ok=True)
    for name, obj in [('study', report), ('hybrid_weights', model)]:
        (out/(name+'.json')).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--encoder', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    try:
        save(args.out, *collect.dataset(args.source, args.jobs), args.encoder)
    except (OSError, ValueError, subprocess.SubprocessError, cv2.error, RuntimeError):
        parser.exit(2, 'Study failed. Check source integrity, detector, cohort and encoder evidence.\n')
