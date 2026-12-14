"""Paired validation. No labels enter segmentation, frame selection or preprocessing."""
import argparse
from pathlib import Path
import json,hashlib
import numpy as np
from workbook import getdata
from core import oof,paired,metrics
from model import fit,apply,metadata

def cohort(source):
    data=getdata(source)
    keys=['age','female','h','w','waist','hip','fat','fatkg']
    complete={k:r for k,r in data.items() if all(np.isfinite(r[f]) for f in keys)}
    if any(abs(100*d['fatkg']/d['w']-d['fat'])>=.2 for d in complete.values()):raise ValueError('reference inconsistency')
    return complete

def folds(keys,seed='paired3/'):
    idx=sorted(range(len(keys)),key=lambda j:hashlib.sha256((seed+keys[j]).encode()).digest())
    groups=np.empty(len(keys),int)
    groups[idx]=np.arange(len(keys))%5
    return groups

def summarize(y,mat,groups,ids,sex,tests):
    pred={k:oof(x,y,groups) for k,x in mat.items()}
    report={'mae_and_errors':{name:metrics(y,p) for name,p in pred.items()},'paired':{},
            'by_recorded_sex':{label:{name:metrics(y[sex==i],p[sex==i]) for name,p in pred.items()}
                               for i,label in enumerate(['men','women']) if sum(sex==i)>=15}}
    for first,second in tests:
        change=paired(y,pred[first],pred[second])
        report['paired'][first+' minus '+second]=change
    d={k:[] for k in report['paired']}
    for j in range(50):
        g=folds(ids,'sensitivity4/%d/'%j)
        e={k:np.mean(abs(y-oof(x,y,g))) for k,x in mat.items()}
        for first,second in tests:d[first+' minus '+second].append(e[first]-e[second])
    for k,values in d.items():
        report['paired'][k]['lower_of_50']=int(sum(t<0 for t in values))
        report['paired'][k]['split_median']=float(np.median(values))
    return report

def build(keys,data,cache):
    col=lambda f:np.array([data[k][f] for k in keys])
    feat=lambda f:np.array([cache[k][f] for k in keys])
    meta=metadata(*map(col,['age','female','h','w']))
    crop=feat('crop')
    return col,feat,meta,crop

def distribution(v):
    return dict(zip(('min','median','max'),np.quantile(v,[0,.5,1]).tolist()))

def study(data,cache):
    rubric=lambda k:hashlib.sha256(('paired3/'+k).encode()).digest()
    valid=sorted((k for k in data if k in cache and 'crop' in cache[k] and 'v4' in cache[k]),key=rubric)
    detailed=[k for k in valid if 'native' in cache[k].get('detail',{})]
    out={'coverage':dict(clips=len(cache),complete=len(data),usable_all={label:sum(label in r for r in cache.values()) for label in ['crop','v4','topcut','tight']},
          paired_n=len(valid),detail_n=len(detailed),crop_frames=distribution([cache[k]['crop_n'] for k in valid]),
          rgb_frames=distribution([cache[k]['detail']['frames'] for k in detailed]),
          rgb_patches=distribution([cache[k]['detail']['patches'] for k in detailed]))}
    if min(len(valid),len(detailed))<40:raise ValueError('insufficient coverage')
    col,feat,m,c=build(valid,data,cache)
    y=col('fat')
    sex=col('female')
    g=folds(valid)
    out['coverage'].update(folds=np.bincount(g).tolist(),women=int(sex.sum()),age=distribution(col('age')))
    X=dict(mean=np.ones((len(y),1)),sex=sex[:,None],sex_crop=np.c_[sex,c],
           meta=m,v4=feat('v4'),v4_median=feat('v4_median'),crop=c,meta_crop=np.c_[m,c],
           meta_v4=np.c_[m,feat('v4')])
    comparisons=[('crop','mean'),('crop','v4'),('crop','v4_median'),('meta_crop','meta'),
                 ('meta_crop','meta_v4'),('sex_crop','sex')]
    out['bia_pp']=summarize(y,X,g,valid,sex,comparisons)
    out['waist_cm']=summarize(col('waist'),X,g,valid,sex,comparisons)
    # Train on the original cut and change the held-out crop only.
    out['crop_sensitivity']={}
    for test in ['tight','topcut']:
        idx=np.array([i for i,k in enumerate(valid) if test in cache[k]])
        shift=np.array([cache[valid[i]][test] for i in idx])
        pr=np.zeros(len(idx))
        for j in np.unique(g):
            which=g[idx]==j
            pr[which]=apply(fit(c[g!=j],y[g!=j]),shift[which])
        ref=oof(c,y,g)[idx]
        out['crop_sensitivity'][test]=dict(score=metrics(y[idx],pr),base=metrics(y[idx],ref),
            delta=paired(y[idx],pr,ref),mean_absolute_prediction_change=float(abs(pr-ref).mean()))
    dc,_,dm,ds=build(detailed,data,cache)
    def probe(f):return np.array([cache[k]['detail'][f] for k in detailed])
    hi,lo=probe('native'),probe('soft')
    test=[];arms={}
    for key,base in [('shape',ds),('meta_shape',np.c_[dm,ds])]:
        arms[key]=base
        for label,x in [('line',hi[:,:2]),('shade',hi[:,2:4]),('both',hi[:,:4]),('soft',lo[:,:4]),
                        ('colour',hi[:,4:]),('all',hi)]:
            arms[key+'_'+label]=np.c_[base,x]
            test.append((key+'_'+label,key))
        test.extend([(key+'_all',key+'_colour'),(key+'_both',key+'_soft')])
    out['arm_probes_pp']=summarize(dc('fat'),arms,folds(detailed),detailed,dc('female'),test)
    models=dict(schema='cropped-torso-5',reference='Tanita BIA fat percentage',research_only=True,
                supported_metadata={k:distribution(col(k)) for k in ['age','h','w']},
                reference_range=distribution(y),models={})
    for key in ['crop','meta','meta_crop']:
        stats=out['bia_pp']['mae_and_errors'][key]
        models['models'][key]=dict(fit(X[key],y),cv_mae=stats['mae'],cv_p90=stats['p90'])
    return out,models

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('cache',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    results,model=study(cohort(a.source),json.loads((a.cache/'features.json').read_text()))
    a.out.mkdir(parents=True,exist_ok=True)
    for label,res in [('results',results),('weights',model)]:
        (a.out/(label+'.json')).write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
    print(results['coverage'])
    for t in ['bia_pp','waist_cm','arm_probes_pp']:
        print(t,{k:round(v['mae'],4) for k,v in results[t]['mae_and_errors'].items()})
        for k,v in results[t]['paired'].items():
            print(k,round(v['delta'],3),np.round(v['ci95'],3),v['lower_of_50'])
    print(results['crop_sensitivity'])
