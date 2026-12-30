"""Export a fixed set of rounded group statistics. Keep all trajectories private."""
from pathlib import Path
import json,math,sys

ROOT=Path(__file__).resolve().parents[1]
GROUPS=('all','women','lean','other','men')

def pick(data,*names):
    if 'n' in data and data['n']<10:raise ValueError('Small group')
    out={}
    for name in names:
        value=data[name]
        if type(value) not in (int,float) or not math.isfinite(value):
            raise ValueError('Expected a single finite aggregate')
        out[name]=round(value,3)
    return out

def v28(src):
    def read(name):return json.loads((src/(name+'.json')).read_text())
    a=read('studio_results')
    study={}
    for k in ('v27_full','full','scale','correction','all','v28_clips'):
        study[k]={g:pick(a['tests'][k][g],'n','mae','bias','in_band') for g in GROUPS}
    paired={g:pick(a['paired']['full'][g],'n','change','low','high') for g in GROUPS}
    field=read('eligibility')
    eligibility={k:pick(field[k],'native','small','both','changed','combined_both') for k in ('v27','v28')}
    for k in eligibility:
        eligibility[k]['combined']=sum(field[k]['matrix'][1])
        eligibility[k]['upper']=sum(field[k]['matrix'][2])
    intervals={}
    b=read('scaling_results')
    for mode in ('playback','spread'):
        intervals[mode]={}
        for key in ('1_to_4','4_to_8','4_to_12','4_to_all'):
            d=b[mode]['comparisons'][key]['overall']
            row=pick(d,'offered','both','before','after','lost','gained','improved_over_one','worse_over_one')
            row['paired']=pick(d['paired'],'n','change','low','high')
            intervals[mode][key]=row
    c=read('subset_results')
    subsets=pick(c,'offered','complete')
    subsets['mae']={str(i+1):round(float(c['mae'][i]),3) for i in range(4)}
    subsets['four_minus_one']=pick(c['four_minus_one'],'n','change','low','high')
    return dict(study=study,paired=paired,eligibility=eligibility,scaling=intervals,subsets=subsets)

def v29(src):
    data=json.loads((src/'results.json').read_text())
    out={}
    for mode in ('playback','spread'):
        d=data[mode]
        groups={}
        for g in ('all','women','lean','other_women','men','long'):
            rows=d['groups'][g]
            groups[g]={}
            for key in ('v28_first8','v28_full','stop_only','selection_only','v29'):
                row=rows[key]
                report=pick(row,'n','lost','checked','used','mae','bias','below5','better_by_one','worse_by_one')
                report['paired']=pick(row['interval'],'n','change','low','high')
                groups[g][key]=report
        out[mode]=dict(groups=groups,earlier=d['groups']['all']['earlier'],
                       stable=d['reasons'].get('stable',0),idle=d['reasons'].get('idle',0))
    return out

if __name__=='__main__':
    name=sys.argv[1]
    report={'v28':v28,'v29':v29}[name](ROOT/('rerun_'+name))
    print(json.dumps(report,indent=2,allow_nan=False))
