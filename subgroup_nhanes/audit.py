"""Held-out NHANES audit. Local checksum-verified survey records in, aggregates out."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
if __package__:
    from .survey import GROUPS, error, fetch, positive, process
else:
    from survey import GROUPS, error, fetch, positive, process


AGES = ('18–29', '30–39', '40–49', '50–59')
SEX = ('Male', 'Female')
MIN_N = 40


def read(folder):
    """Match the historical complete-case definition, then attach 2017–18 regions."""
    folder = Path(folder)
    rows = [r[:6]+r[7:] for r in process(folder, audit=True)]
    year, age, sex, height, weight, waist, y, race, strata, psu = np.asarray(rows,float).T
    test = year == 2017
    if (not np.isfinite(np.asarray(rows,float)).all() or
            Counter(year) != {2011:2936,2013:3355,2015:2990,2017:2426} or
            set(sex)!={0,1} or set(race)!=set(GROUPS)):
        raise ValueError('Unexpected NHANES sample')
    demo,bmx,dxx = (fetch(name+'_J',folder) for name in ['DEMO','BMX','DXX'])
    eligible, joined, regions, weights = [], [], [], []
    parts = ['DXXLLFAT','DXXRLFAT','DXXTRFAT','DXXLAFAT','DXXRAFAT','DXXHEFAT']
    for i,scan in sorted(dxx.items()):
        d = demo[i]
        a = int(d['RIDAGEYR'])
        if not 18<=a<=59 or d['RIAGENDR'] not in ('1','2'):
            continue
        female = int(d['RIAGENDR']=='2')
        group = int(d['RIDRETH3'])
        eligible.append((a,female,group))
        if scan['DXAEXSTS']!='1' or not positive(scan['DXDTOPF']):
            continue
        size = [bmx.get(i,{}).get(k) for k in ['BMXHT','BMXWT','BMXWAIST']]
        if not all(map(positive,size)):
            continue
        joined.append([a,female,*size,scan['DXDTOPF'],group,d['SDMVSTRA'],d['SDMVPSU']])
        weights.append(float(d['WTMEC2YR']))
        if not all(positive(scan[k]) for k in parts):
            regions.append([np.nan]*4)
            continue
        ll,rl,trunk,la,ra,head = [float(scan[k]) for k in parts]
        total = float(scan['DXDTOTOT'])
        fat = float(scan['DXDTOFAT'])
        if (abs(ll+rl+trunk+la+ra+head-fat)>.5 or
                abs(100*fat/total-float(scan['DXDTOPF']))>.051):
            raise ValueError('Inconsistent DXA components')
        regions.append(100*np.array([fat,ll+rl,trunk,la+ra+head])/total)
    if (not np.array_equal(np.asarray(joined,float),np.asarray(rows,float)[test,1:]) or
            np.any(np.array(weights)<=0) or not np.isfinite(weights).all()):
        raise ValueError('Later-cycle join or weight mismatch')
    return (test,age,sex,height,weight,waist,y,race[test],strata[test],psu[test],
            np.asarray(weights),np.asarray(regions),np.array(eligible))


def models(test,age,sex,h,w,waist,y):
    """All estimators use the historical fixed ridge penalty. Hold out the entire last wave."""
    bmi = w/(.01*h)**2
    sizes = np.c_[h,w,bmi,bmi**2,waist,waist/h]
    expanded = np.c_[sizes,age,np.maximum(age-30,0),np.maximum(age-45,0)]
    outputs = {}
    for name,x in [('size',sizes),('size_age',expanded)]:
        outputs[name] = error(x,y,test)
        result = np.full(test.sum(),np.nan)
        for code in (0,1):
            sel = sex==code
            result[sel[test]] = error(x[sel],y[sel],test[sel])
        if not np.isfinite(result).all():
            raise ValueError('Missing held-out errors')
        outputs[name+'_sex'] = result
    z = np.c_[age,h,w,bmi,bmi**2]
    outputs['legacy'] = error(np.c_[sex,z,z*sex[:,None],waist,waist/h],y,test)
    return outputs


class Design:
    """Unweighted or weighted linearized domain means using the survey PSU structure."""
    def __init__(self, strata, psu):
        pieces = []
        for s in np.unique(strata):
            idx = strata==s
            if set(psu[idx])!={1,2}:
                raise ValueError('Need two variance units per stratum')
            pieces.append(np.where(idx,np.where(psu==1,1,-1),0))
        self.units = np.array(pieces)

    def interval(self, value, influence, domain):
        u = self.units[:,domain]
        df = int(((u==1).any(1)&(u==-1).any(1)).sum())
        if df<1:
            raise ValueError('Insufficient design degrees of freedom')
        se = float(np.linalg.norm(self.units@influence))
        d = float(t.ppf(.975,df))*se
        return dict(mean=float(value), ci95=[float(value-d),float(value+d)],df=df)

    def mean(self,x,domain,weight=None):
        w = domain.astype(float) if weight is None else weight*domain
        w /= w.sum()
        m = w@x
        return self.interval(m,w*(x-m),domain)

    def difference(self,x,a,b):
        if (a&b).any() or min(a.sum(),b.sum())<MIN_N:
            raise ValueError('Require disjoint supported groups')
        l,r = x[a].mean(),x[b].mean()
        influence = a*(x-l)/a.sum()-b*(x-r)/b.sum()
        return self.interval(l-r,influence,a|b)


def domains(age,sex,race):
    ages = np.searchsorted([30,40,50],age,side='right')
    result = {'overall':{'All':np.ones(len(age),bool)},
              'sex':{name:sex==j for j,name in enumerate(SEX)},
              'age':{name:ages==j for j,name in enumerate(AGES)},
              'race_and_hispanic_origin':{name:race==j for j,name in GROUPS.items()}}
    for key in ['age','race_and_hispanic_origin']:
        result[key+'_by_sex'] = {name+' / '+s:mask&other for name,mask in result[key].items()
                                 for s,other in result['sex'].items()}
    return result


def panel(errors,design,mask,n,weight):
    out = dict(retained=int(mask.sum()),adult_dxa_records=int(n))
    if mask.sum()<MIN_N:
        return out
    for name,e in errors.items():
        out[name] = dict(bias=design.mean(e,mask),mae=design.mean(abs(e),mask))
    final = errors['size_age_sex']
    out['mec_sensitivity'] = dict(bias=design.mean(final,mask,weight),
                                  mae=design.mean(abs(final),mask,weight))
    for a,b in [('size_age_sex','size'),('size_age_sex','size_age'),('size_age_sex','size_sex')]:
        out[a+'_minus_'+b] = design.mean(abs(errors[a])-abs(errors[b]),mask)
    return out


def standardized(regions,age,sex,h,bmi,waist,design,with_height):
    """Female minus male at a shared distribution of measured-size and age cells."""
    cells = [np.searchsorted([30,40,50],age,side='right'),np.floor(bmi/2.5),np.floor((waist/h)/.025)]
    if with_height:
        cells.append(np.floor(h/10))
    valid = np.isfinite(regions).all(axis=1)
    _,index = np.unique(np.column_stack(cells),axis=0,return_inverse=True)
    index = index.ravel()
    counts = np.array([np.bincount(index,weights=valid&(sex==j)) for j in (0,1)])
    support = (counts.min(axis=0)>=2)
    cell_weight = counts.prod(axis=0)/np.maximum(1,counts.sum(axis=0))*support
    if cell_weight.sum() <= 0:
        raise ValueError('No overlapping cells')
    cell_weight /= cell_weight.sum()
    domain = valid&support[index]
    if not np.isfinite(cell_weight).all() or domain.sum()<MIN_N:
        raise ValueError('Insufficient overlap')
    out = {'regional_n':int(valid.sum()), 'cells':int(support.sum()), 'n':int(domain.sum()),
           'female_n':int((domain&(sex==1)).sum())}
    for label,values in zip(('total','legs','trunk','arms_and_head','age','height_cm','bmi','waist_height'),
                            [*regions.T,age,h,bmi,waist/h]):
        diff = 0.
        influence = np.zeros(len(age))
        for j,sign in [(0,-1),(1,1)]:
            sel = domain&(sex==j)
            idx = index[sel]
            sums = np.bincount(idx,weights=values[sel],minlength=len(cell_weight))
            means = sums/np.maximum(1,counts[j])
            diff += sign*(cell_weight@means)
            influence[sel] = sign*cell_weight[idx]*(values[sel]-means[idx])/counts[j,idx]
        out[label] = design.interval(diff,influence,domain)
    return out


def evaluate(folder):
    test,age,sex,h,w,waist,y,race,strata,psu,weights,regions,eligible = read(folder)
    errors = models(test,age,sex,h,w,waist,y)
    design = Design(strata,psu)
    age,sex,h,w,waist = [v[test] for v in (age,sex,h,w,waist)]
    groups = domains(age,sex,race)
    before = domains(*eligible.T)
    report = dict(train_n=int((~test).sum()),test_n=int(test.sum()),adult_dxa_records=len(eligible),
                  units='Body-fat percentage points. Signed errors equal prediction minus DXA.',
                  training='2011–16',testing='2017–18',model_input='Measured sizes with specified covariates only')
    for k,labels in groups.items():
        report[k] = {name:panel(errors,design,mask,before[k][name].sum(),weights)
                     for name,mask in labels.items()}
    contrasts = {}
    for k,labels in groups.items():
        if k not in ('sex','age','race_and_hispanic_origin'):
            continue
        for name,mask in labels.items():
            contrasts[name+' minus remaining sample'] = {
                key:{'bias':design.difference(v,mask,~mask),'mae':design.difference(abs(v),mask,~mask)}
                for key,v in errors.items() if key in ('size','size_age_sex')}
    report['contrasts'] = contrasts
    comparisons = {}
    full = errors['size_age_sex']
    for key in ('age', 'race_and_hispanic_origin'):
        for label, mask in groups[key].items():
            female = mask & (sex == 1)
            male = mask & (sex == 0)
            if min(female.sum(), male.sum()) >= MIN_N:
                comparisons[label] = {
                    'bias': design.difference(full, female, male),
                    'mae': design.difference(abs(full), female, male),
                }
    report['size_age_sex_female_minus_male'] = comparisons
    report['regional'] = {k:standardized(regions,age,sex,h,w/(h*.01)**2,waist,design,flag)
                          for flag,k in [(True,'with_height'),(False,'without_height')]}
    original = json.loads((HERE/'group_audit.json').read_text())
    for key,sub in original['groups'].items():
        result = report['overall']['All'] if key=='Overall' else report['race_and_hispanic_origin'][key]
        for metric in ('bias','mae'):
            if not np.allclose(result['legacy'][metric]['ci95'],sub['plus_waist'][metric]['ci95'],atol=1e-8,rtol=0):
                raise ValueError('Failed to reproduce prior audit')
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=HERE.parent/'samples'/'nhanes')
    parser.add_argument('--out',type=Path,default=HERE/'results.json')
    args = parser.parse_args()
    result = evaluate(args.source)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for k in ('overall','sex','age','race_and_hispanic_origin'):
        for label,entry in result[k].items():
            print(label,entry['retained'],*(round(entry['size_age_sex'][m]['mean'],3) for m in ('mae','bias')))
