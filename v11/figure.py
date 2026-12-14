"""Draw the three aggregate experiments. No case data or individual images."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE=Path(__file__).resolve().parent

def read(path):
    return json.loads((HERE/path).read_text())


def draw():
    plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','svg.hashsalt':'v11'})
    upper=read('upper/results.json')
    repeat=read('upper/repeat.json')
    main=upper['area']['field']['ara']
    walk=read('walk/results.json')['walking']['UGS']['all_profiles']['all']['scores']
    noise=read('noise/results.json')['testB']['hip_cv']['models']
    ink='#142C3C'
    muted='#516674'
    blue='#286286'
    teal='#007768'
    rust='#B34F35'
    fig=plt.figure(figsize=(14.8,6.5), facecolor='#F1F5F4')
    fig.text(.035,.932,'What changes when the camera setup changes?',color=ink,
             fontsize=22,fontweight='bold',va='top')
    fig.text(.036,.842,'Three separate tests    /    Compare bars within each panel. Lower error is better.',fontsize=12,color=muted)
    def panel(i,title,subtitle,rows,limit,note,count=False):
        left=.035+i*.315
        fig.add_artist(FancyBboxPatch((left,.082),.296,.69,
            transform=fig.transFigure,boxstyle='round,pad=0.005,rounding_size=0.012',
            facecolor='white',linewidth=.7,edgecolor='#D6E0E0',zorder=0))
        fig.text(left+.014,.707,title,fontsize=14,weight='bold',color=ink)
        fig.text(left+.014,.653,subtitle,fontsize=10.1,color=muted)
        ax=fig.add_axes([left+.015,.251,.259,.356])
        ax.set_xlim(0,limit)
        ax.set_ylim(-.6,3.55)
        ax.axis('off')
        for n,(label,value,color) in enumerate(rows):
            y=3-n
            ax.text(0,y+.22,label,fontsize=10.5,va='bottom',color=ink)
            ax.barh(y,limit,height=.23,color='#EFF3F4')
            ax.barh(y,value,height=.23,color=color)
            ax.text(limit,y+.22,str(value) if count else f'{value:.2f}',fontsize=11,
                    fontweight='bold',color=color,va='bottom',ha='right')
        fig.text(left+.014,.137,note,fontsize=10.2,color=muted,linespacing=1.42)
    panel(0,'Upper-body coverage','299 field images  /  count passing',[
        ('Earlier complete torso',upper['original_ara_torso'],blue),
        ('Upper silhouette area',main['geometry'],teal),
        ('Also within training range',main['in_feature_range'],teal),
        ('Still in range at 97% size',repeat['area']['ara']['both_in_feature_range'],teal)],55,
        'Only 5.7% passed both size checks.\nNo body-fat readings were available.',True)
    panel(1,'Walking silhouettes','396 adults  /  mean absolute error in points',[
        (label,walk[k]['mae'],col) for label,k,col in [
        ('Studio mean','studio_mean',blue),('Studio torso fit','torso',rust),
        ('Studio torso + hips','torso_hip',rust),('Refit on walking data','local_torso_hip',teal)]],12.5,
        'Direct transfer missed even the mean\nbaseline. The refit held out each walker.')
    panel(2,'Simulated size errors','2,424 adults  /  mean absolute error in points',[
        (label,noise[m][k]['mae']['All']['mean'],col) for label,m,k,col in [
        ('Waist only','waist','shared',blue),('Waist + hips','waist_hip','shared',teal),
        ('Waist + hips, pooled views','waist_hip','pooled',teal),
        ('Waist + hips, upper bands only','waist_hip','upper8',rust)]],6,
        'Hip measurements helped in simulation.\nAveraging views saved just 0.035 points.')
    fig.text(.036,.022,'v11    /    ARA  •  Health&Gait with BIA  •  BodyM errors applied to NHANES measurements with DXA',fontsize=9.4,color=muted)
    fig.savefig(HERE/'overview.svg',metadata={'Date':None})
    svg = HERE/'overview.svg'
    svg.write_text(''.join(line.rstrip()+'\n' for line in svg.read_text().splitlines()))
    fig.savefig(HERE/'overview.png',dpi=130)
    plt.close(fig)


if __name__=='__main__':
    draw()
