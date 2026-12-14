"""Post-hoc transfer diagnosis and repeated person splits. Never select a new model here."""
import numpy as np
import metrics
import sets
import bodym
import hybrid
import fusion


def anatomy_alignment(s, ratios):
    """Affinely map band means and SDs into BodyM coordinates using training adults only."""
    net = bodym.load()
    out = {}
    for kind in sets.KINDS:
        ref, raw, mapped, baseline, augmented = [], [], [], [], []
        for fold in range(5):
            train = s.ids[s.ids%5 != fold]
            mask = (s.owner%5 != fold) & s.training
            source = s.contour[mask]
            _, ids, counts = np.unique(s.owner[mask],return_inverse=True,return_counts=True)
            w = 1./counts[ids]
            w = w/w.sum()
            center = w@source
            sd = np.sqrt(w@(source-center)**2)
            normalized = (s.contour-center)/sd*net['scale']+net['center']
            if np.min(normalized) <= 0:
                raise ValueError('Extrapolation in alignment check')
            encoded = bodym.encode(net,normalized)
            anchor = s.fit(train)['anchor']
            pred = sets.supported(anchor,s.x,s.contour)
            x = np.c_[s.x[:,:sets.BASE],encoded]
            m = hybrid.fit(x[mask],s.y,s.owner[mask],anchor['v7']['ridge'],anchor['v7']['stability'])
            estimate = fusion.apply(m,x)
            for i in s.ids[s.ids%5==fold]:
                ix = np.flatnonzero((s.kind==kind)&(s.owner==i))
                if len(ix) >= 2:
                    ref.append(ratios[i])
                    raw.append(s.anatomy[ix].mean(0))
                    mapped.append(encoded[ix].mean(0))
                ix = ix[pred['ok'][ix]]
                if len(ix) >= 2:
                    baseline.append(pred['v7'][ix].mean()-s.y[i])
                    augmented.append(estimate[ix].mean()-s.y[i])
        residual = np.array(mapped)-np.array(ref)
        out[kind] = dict(n=len(raw), raw_mae=abs(np.array(raw)-ref).mean(0).tolist(),
                         aligned_mae=abs(residual).mean(0).tolist(),
                         aligned_bias=residual.mean(0).tolist(), paired_bia_n=len(baseline),
                         augmented_bia_mae=float(np.mean(np.abs(augmented))),
                         augmented_minus_v7=metrics.delta(np.array(augmented),np.array(baseline)))
    return out


def resplit(s, repeats=20):
    """Same adults reused, different partitions. Summaries measure split sensitivity only."""
    keys = ('v7','v7_cal','joint','joint_cal')
    comparisons = [('v7_cal','v7'),('joint','v7'),('joint_cal','v7'),('joint_cal','v7_cal')]
    history = {k:[] for k in sets.KINDS}
    for repeat in range(repeats):
        group = np.random.default_rng(8100+repeat).permutation(len(s.ids))%5
        rows = []
        for fold in range(5):
            fit = s.calibrated_fit(s.ids[group!=fold])
            rows.extend(s.corrected(fit,s.ids[group==fold]))
        for kind in sets.KINDS:
            subset = [r for r in rows if r['kind']==kind]
            if len(subset) < fusion.MIN_N:
                raise ValueError('Insufficient comparison coverage')
            vals = {k:float(np.mean([abs(r['scores'][k]-s.y[r['i']]) for r in subset])) for k in keys}
            history[kind].append(dict(n=len(subset),**{a+'-'+b:vals[a]-vals[b]
                                                       for a,b in comparisons}))
        if (repeat+1)%5 == 0:
            print('Sensitivity runs',repeat+1,flush=True)
    def summarize(rows):
        def stats(k):
            values = np.array([r[k] for r in rows])
            return dict(lower=int(np.sum(values<0)),median=float(np.median(values)),
                        span=[float(values.min()),float(values.max())])
        counts = [r['n'] for r in rows]
        return dict(n_min=min(counts),n_max=max(counts),
                    comparisons={a+'-'+b:stats(a+'-'+b) for a,b in comparisons})
    return {k:summarize(rows) for k,rows in history.items()}


def checks(study, ratios):
    return dict(secondary_only=True, repeats=20, alignment=anatomy_alignment(study,ratios),
                repeated_folds=resplit(study))
