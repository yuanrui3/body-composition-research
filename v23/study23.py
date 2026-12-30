"""Studio-only ablations, controls, and calibration checks. Keep case files private."""
import json
import os
import sys
from pathlib import Path
import numpy as np
import model23 as m

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'v22'))
import study22 as old
s = old.s
v = old.m.base
report = s.study.study19.study18.report
PRIVATE = ROOT/'rerun_v23'
BLOCKS = {'full':'angles', 'pool':'contrast'}
CANDIDATE = 'full_angles_consistent'


def geometry(legacy, bags):
    rows = json.loads((ROOT/'rerun_studio/studio.json').read_text())['rows']
    features = []
    for i, a in enumerate(legacy):
        with np.load(ROOT/'rerun_v20/embeddings'/f'{i}.npz') as data:
            ids = data['ids'][np.isfinite(a[:,:,0]).all((0,2))]
        features.append(np.asarray([rows[i][j]['full']['portrait'][:6] for j in ids],float))
        assert features[-1].shape == (len(bags[i]),6) and np.isfinite(features[-1]).all()
    return features


def selection(p, y):
    slope, intercept = np.polyfit(p, y, 1)
    e = p-y
    rng = np.random.default_rng(2301)
    simulated = p + rng.permuted(np.tile(e.mean()-e, (10000,1)), axis=1)
    below = simulated < 20
    counts = below.sum(1)
    null = ((p-simulated)*below).sum(1)[counts>0]/counts[counts>0]
    observed = e[y<20].mean()
    return dict(n=len(p), slope=slope, intercept=intercept, observed=observed,
                draws=len(null), null_mean=null.mean(), null_interval=np.quantile(null,[.025,.975]),
                fraction_at_least_observed=(null>=observed).mean(),
                predicted_below20=old.metrics(p[p<20],y[p<20]) if (p<20).any() else None)


def run():
    os.umask(0o077)
    PRIVATE.mkdir(exist_ok=True,mode=0o700)
    legacy,bags,y,f,_,first,styles = s.load()
    geo = geometry(legacy,bags)
    bases,_,_ = s.verify_vectors(s.CACHE/'cpu.npz',first,styles)
    folds = np.arange(len(y))%5
    ok = np.array([len(b)>=2 for b in bags])
    with np.load(ROOT/'rerun_v22/oof.npz') as d:
        original = d['scores'][:,:2]
        raw = d['raw'][:,:2]
    fixed = np.isfinite(original).all(1)
    assert ok.sum()==100 and fixed.sum()==96
    output,sd,shift,accepted = {},{},{},{}
    shuffles = {name:np.full((99,len(y)), np.nan) for name in BLOCKS}
    for fold in range(6):
        train = np.flatnonzero(ok & (folds!=fold))
        held = np.flatnonzero(ok & (folds==fold))
        proj = bases[fold,:6]
        if fold==5:
            held = train
        x = v.transform(np.vstack([bags[i] for i in train]),proj)
        ids = np.repeat(np.arange(len(train)),[len(bags[i]) for i in train])
        center = m.groups(x.reshape(len(x),-1),ids).reshape(len(train),6,-1)
        ref = np.array([np.isfinite(a[0,:,0]).all(-1).sum()>=2 for a in legacy])
        yr = y[ref & (folds!=fold)]
        base = v.fit(center,y[train],proj,styles[train,:6],[yr.min(),yr.max()])
        if fold==5:
            base = v.load(ROOT/'rerun_v21/cpu/full.npz')
        testids = np.repeat(np.arange(len(held)),[len(bags[i]) for i in held])
        z = v.transform(np.vstack([bags[i] for i in held]+[styles[held,:6,-1]]),proj)
        n = len(testids)
        starts = np.r_[0,np.cumsum(np.bincount(testids))[:-1]]
        torso = m.groups(z[:n,0],testids)
        support = v.support(base,torso)
        def record(name, values):
            means = m.groups(values[:n,None],testids).ravel()
            variance = m.groups(((values[:n]-means[testids])**2)[:,None],testids).ravel()
            valid = support & (means>=yr.min()) & (means<=yr.max())
            for dest, vec in ((output,means),(sd,np.sqrt(variance)),(shift,abs(values[starts]-values[n:]))):
                dest.setdefault(name,np.full(len(y),np.nan))[held] = vec
            accepted.setdefault(name,np.zeros(len(y),bool))[held] = valid
        if fold<5:
            record('v21', np.einsum('ijk,jk->i',z,base['beta'])+base['bias'])
        parts,xt,zt = {},{},{}
        for key in ('full','angles','pool','contrast','geometry'):
            if fold==5 and key not in ('full','angles'):
                continue
            train_x = np.vstack([geo[i] for i in train]) if key=='geometry' else x
            test_x = np.vstack([geo[i] for i in held]) if key=='geometry' else z
            parts[key] = m.prep(train_x,ids,key)
            xt[key],zt[key] = m.encode(parts[key],train_x),m.encode(parts[key],test_x)
        for name,extra in BLOCKS.items():
            if fold==5 and name!='full':
                continue
            for penalty in (0,1):
                if fold==5 and not penalty:
                    continue
                fit = m.Fit(xt[name],ids,y[train],penalty)
                kernel = zt[name] @ fit.x.T
                for tag in (None,extra,'geometry'):
                    if tag=='geometry' and not penalty:
                        continue
                    if fold==5 and tag!=extra:
                        continue
                    title = name+('_'+tag if tag else '')+('_consistent' if penalty else '')
                    a,b = fit.solve(xt.get(tag))
                    scores = fit.intercept+kernel @ a
                    if tag:
                        scores[:len(zt[tag])] += zt[tag] @ b
                    if fold==5:
                        assert title==CANDIDATE
                        np.savez(PRIVATE/'model.npz', schema='v23-1',field_validated=False,
                                 fingerprint=old.m.fingerprint(base),beta=fit.x.T @ a,gamma=b,bias=fit.intercept,
                                 **{k+'_'+j:parts[k][j] for k in (name,extra) for j in ('center','scale')})
                        import predict23
                        model,weights = predict23.load()
                        np.testing.assert_allclose(predict23.frame_scores(weights,z),scores,atol=1e-8)
                        for j,i in enumerate(held):
                            out = predict23.compare(model,weights,bags[i])
                            if out['v23'] is not None:
                                np.testing.assert_allclose(out['v23'],scores[:n][testids==j].mean(),atol=1e-8)
                        continue
                    record(title,scores)
                    if tag=='geometry':
                        shift[title][held]=np.nan
                if fold<5 and penalty:
                    rng = np.random.default_rng(23000+fold)
                    # Shuffle the extra person averages in training only. Keep deviations fixed.
                    for j in range(99):
                        a,b = fit.solve(xt[extra],rng.permutation(len(train)))
                        q = fit.intercept+kernel[:n] @ a+zt[extra][:n] @ b
                        shuffles[name][j,held] = m.groups(q[:,None],testids).ravel()
    np.testing.assert_allclose(output['v21'],raw[:,0],atol=1e-6,equal_nan=True)
    np.testing.assert_array_equal(accepted['v21'],fixed)
    output['v22'] = raw[:,1]
    accepted['v22'] = np.isfinite(original[:,1])
    np.savez(PRIVATE/'oof.npz',**output)
    out = dict(offered=len(y), complete=int(ok.sum()), fixed=int(fixed.sum()),models={},controls={})
    for name,p in output.items():
        assert np.isfinite(p[ok]).all()
        row = dict(accepted=int(accepted[name].sum()), lost=int((fixed&~accepted[name]).sum()),
                   all_complete=old.metrics(p[ok],y[ok]), between_sd=p[fixed].std(),
                   mae_change=report(abs(p[fixed]-y[fixed]),abs(output['v21'][fixed]-y[fixed])))
        if name in sd:
            row['within_sd'] = sd[name][fixed].mean()
            if np.isfinite(shift[name][ok]).all():
                row['lighting_drift'] = shift[name][ok].mean()
        for k,g in old.groups(y,f,output['v21']).items():
            use = g&fixed
            row[k] = old.metrics(p[use],y[use])
        out['models'][name]=row
        print(name,*(round(row[k]['mae'],3) for k in ('all','women','lean_women','other_women')),
              round(row.get('within_sd',0),3),round(row['between_sd'],3),row['lost'])
    for key,extra in BLOCKS.items():
        p = output[key+'_'+extra+'_consistent'][fixed]
        q = output[key+'_consistent'][fixed]
        diff = report(abs(p-y[fixed]),abs(q-y[fixed]))
        random_mae = abs(shuffles[key][:,fixed]-y[fixed]).mean(1)
        assert np.isfinite(random_mae).all()
        geom = out['models'][key+'_geometry_consistent']['all']['mae']
        mae = abs(p-y[fixed]).mean()
        out['controls'][key]=dict(mae_change=diff,geometry_mae=geom,shuffled_mean=random_mae.mean(),
            beaten=int((random_mae>mae).sum()),trials=len(random_mae),
            passed=bool(diff['ci95'][1]<0 and geom>mae and (random_mae>mae).mean()>=.95))
    out['calibration_women'] = {k:selection(output[k][fixed&f],y[fixed&f]) for k in ('v21','v22',CANDIDATE)}
    r,t = [out['models'][key] for key in ('v21',CANDIDATE)]
    checks = dict(coverage=t['lost']==0,paired=t['mae_change']['ci95'][1]<0,
                  stability=t['within_sd']<=.9*r['within_sd'],spread=t['between_sd']>=.95*r['between_sd'],
                  groups=all(t[k]['mae']<=r[k]['mae'] for k in ('women','lean_women','other_women')),
                  extra=out['controls']['full']['passed'])
    out['criteria'] = {k:bool(a) for k,a in checks.items()}
    out['promote'] = all(checks.values())
    s.study.save(PRIVATE/'results.json',out)


if __name__=='__main__':
    run()
