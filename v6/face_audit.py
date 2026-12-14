"""Audit a same-visit face cohort. All outputs are aggregate, without fitted weights."""
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
from fusion import clean, number, META, BASE, design, fit, apply, score, compare

def read_people(csv_path):
    records={}
    with Path(csv_path).open(encoding='utf-8-sig',newline='') as h:
        reader=csv.DictReader(h)
        header=reader.fieldnames or []
        if len(set(header))!=len(header) or not set((*BASE,'face_ratio'))<=set(header):
            raise ValueError('Expected person_id, reference_pct, reference_method and face_ratio')
        for raw in reader:
            if None in raw or any(v is None for v in raw.values()):raise ValueError('Invalid row width')
            d={k:clean(v) for k,v in raw.items()}
            key=d['person_id']
            if not key or key in records:raise ValueError('Provide one prespecified visit per unique person.')
            if not d['reference_method']:raise ValueError('Reference method required')
            row={'group':d.get('group',''),'source':(d.get('cohort',''),d['reference_method'])}
            for k in (*META,'face_ratio','reference_pct'):
                if d.get(k):row[k]=number(k,d[k])
            records[key]=row
    if len({v['source'] for v in records.values()})!=1:
        raise ValueError('Use exactly one cohort and measurement protocol.')
    return records

def _audit(recs,metadata):
    required=['reference_pct']+list(META)*int(metadata)
    eligible=[k for k,d in recs.items() if all(f in d for f in required)]
    available=[k for k in eligible if 'face_ratio' in recs[k]]
    available.sort(key=lambda k:hashlib.sha256(('face6/'+k).encode()).digest())
    result={'eligible':len(eligible),'usable':len(available),'groups':{},
            'unreported':sum(not recs[k]['group'] for k in eligible)}
    reported={recs[k]['group'] for k in eligible} - {''}
    for g in sorted(reported):
        n=sum(recs[k]['group']==g for k in eligible)
        if n>=15:
            result['groups'][g]=dict(eligible=n,usable=sum(recs[k]['group']==g for k in available))
    if len(available)<40:return dict(result,status='insufficient_paired_people')
    base=list(META) if metadata else []
    y=np.array([recs[k]['reference_pct'] for k in available])
    folds=np.arange(len(y))%5
    def error(fields):
        x=np.array([design(recs[k],fields) for k in available])
        pred=np.zeros_like(y)
        for j in range(5):
            tr=folds!=j
            pred[~tr]=apply(fit(x[tr],y[tr],fields),x[~tr]) if fields else y[tr].mean()
        return pred-y
    e0=error(base); e1=error(base+['face_ratio'])
    def summary(idx):
        return dict(baseline_error=score(e0[idx]),candidate_error=score(e1[idx]),
                    delta_mae=compare(e1[idx],e0[idx]))
    result.update(summary(slice(None)),status='evaluated')
    for g,r in result['groups'].items():
        if r['usable']>=15:r.update(summary(np.array([recs[k]['group']==g for k in available])))
    return result

def audit(path):
    people=read_people(path)
    return dict(reference=next(iter(people.values()))['source'][1],participants=len(people),
                face_vs_training_mean=_audit(people,False),face_plus_metadata_vs_metadata=_audit(people,True))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv',type=Path)
    print(json.dumps(audit(p.parse_args().csv),indent=2,allow_nan=False))
