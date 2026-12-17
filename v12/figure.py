"""Regenerate the paired-error chart from aggregate results, offline."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import json
import numpy as np

HERE = Path(__file__).resolve().parent


def entries(report):
    def pick(kind, label, group='all', model='front_side'):
        r = report[kind]['untrimmed'][group]
        b = 'front' if kind=='pooled' else 'two_front'
        return label, r['n'], r['scores'][b]['mae'], r['scores'][model]['mae'], r['change'][model+'_minus_'+b]
    def main(group, label):
        r = report['v10']['all_supported'][group]
        return label, r['n'], r['scores']['front']['mae'], r['scores']['front_side']['mae'],r['change']
    return [pick('random','All adults'),pick('random','Women','women'),pick('random','Men','men'),
            pick('arm_separated','Arm-separated front'),
            pick('pooled','Separate widths'), pick('pooled','Elliptical area proxy',model='ellipse'),
            main('all','All supported adults'),
            main('women','Women'), main('men','Men')]


def render():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams['svg.hashsalt']='v12-paired-angles'
    report = json.loads((HERE/'results/study.json').read_text())
    data = entries(report)
    fig = plt.figure(figsize=(11.9,7.5),facecolor='white')
    dark,muted,main,gray = '#142c41','#476079','#007770','#405899'
    def text(x,y,s,size=10,color=dark,bold=False,align='left'):
        fig.text(x,y,s,fontsize=size,va='center',ha=align,color=color,
                 fontweight='bold' if bold else 'normal')
    text(.03,.946,'Does a side view reduce body-fat estimation error?',19,bold=True)
    text(.03,.892,'Studio video frames  /  Tanita BIA reference  /  Mean absolute error in percentage points',11,muted)
    text(.03,.82,'Comparison',10,muted,True)
    for x,label in [(.255,'Adults'),(.34,'Front'),(.43,'With side'),(.637,'Paired change'),(.89,'Change [95% interval]')]:
        text(x,.82,label,10,muted,True,'center')
    for h,s in [(.758,'Two frames    ·    Two fronts  vs.  one front + one side'),
                (.50,'All frames    ·    Front medians vs. both views'),
                (.348,'Session    ·    v10 with hips and thighs, plus a side correction')]:
        text(.03,h,s,10,main,True)
    ys = [.704,.654,.604,.554,.449,.399,.296,.246,.196]
    left = min([x[4]['ci95'][0] for x in data]+[-.3])
    right = max([x[4]['ci95'][1] for x in data]+[.3])
    extent = np.ceil(max(-left,right)*4)/4
    ax=fig.add_axes([.502,.163,.275,.605])
    ax.set(xlim=(-extent*1.04,extent*1.04), ylim=(.163,.768), yticks=[])
    ax.spines[:].set_visible(False)
    ax.axvline(0,color='#91a4b0',lw=1,ls='--')
    ax.set_xticks([-extent,0,extent])
    ax.tick_params(length=0,labelsize=9,labelcolor=muted)
    for idx, (y,(name,n,a,b,c)) in enumerate(zip(ys,data,strict=True)):
        v = c['mean']
        lo,hi = c['ci95']
        color = main if hi < 0 or lo > 0 else gray
        text(.03,y,name,10,bold=idx in (0,6))
        for x,z in [(.255,str(n)),(.34,f'{a:.2f}'),(.43,f'{b:.2f}')]:
            text(x,y,z,10,dark,idx in (0,6),'center')
        ax.plot([lo,hi],[y,y],lw=2,color=color,solid_capstyle='round')
        ax.scatter(v,y,marker='D',color=color,s=29,zorder=3)
        text(.89,y,f'{v:+.3f}  [{lo:+.3f}, {hi:+.3f}]'.replace('-','−'),9.4,color,idx in (0,6),'center')
    text(.64,.098,'Lower error with side     ←   0   →     Higher error with side',9,muted,False,'center')
    a,b = report['random']['refit']['ci95']
    text(.03,.058,'Each adult counts once per row. Intervals resample adults with predictions fixed. Coverage and models differ across comparisons.',9,muted)
    text(.03,.025,f'After refitting on resampled adults, the first comparison has a wider 95% interval [{a:+.3f}, {b:+.3f}] that includes zero.'.replace('-','−'),9,dark,True)
    svg = HERE/'results/paired.svg'
    fig.savefig(svg,metadata={'Date':None})
    svg.write_text(''.join(line.rstrip()+'\n' for line in svg.read_text().splitlines()))
    fig.savefig(HERE/'results/paired.png',dpi=145)
    plt.close(fig)


if __name__=='__main__':
    with TemporaryDirectory() as cache:
        os.environ['MPLCONFIGDIR'] = cache
        render()
