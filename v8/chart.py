"""Rebuild the optional figure from aggregate evidence only. Requires Matplotlib."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

DEFAULT = Path(__file__).resolve().parent/'results'
ARMS = [
    ('anatomy', 'Add BodyM ratios'),
    ('selected', 'Best technical view'),
    ('quality', 'Weight by quality'),
    ('diverse', 'Weight by quality and pose'),
    ('joint', 'Joint model'),
    ('v7_cal', 'Recalibrated v7'),
    ('joint_cal', 'Recalibrated joint model'),
]


def plot(folder, preview=False):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    mpl.rcParams.update({'svg.hashsalt':'body-v8', 'svg.fonttype':'none',
                         'font.family':'DejaVu Sans','font.size':11})
    data = json.loads((folder/'experiment.json').read_text())
    ink, muted, rule = '#162D42','#496076','#DDE5EB'
    fig = plt.figure(figsize=(12,5.85),facecolor='white',dpi=120)
    fig.text(.03,.914,'How much did each change improve the estimate?',
             color=ink,size=21,weight='bold')
    fig.text(.03,.85,'Change in mean absolute error versus averaging all eligible v7 views, in percentage points.',
             color=muted,size=13)
    for j,(key,label,color) in enumerate([('crop','Portrait crops','#006F70'),
                                          ('full','Full frames','#315DAB')]):
        panel = data[key]['v7_eligible']
        ax = fig.add_axes([.287+.355*j,.224,.281,.513])
        ax.set_title(f"{label}   ·   {panel['n']} adults",loc='left',pad=11,
                     color=color,size=13,weight='bold')
        ax.set_ylim(6.5,-.5)
        ax.set_xlim(-.405,.405)
        ax.set_xticks([-.4,-.2,0,.2,.4],['−0.4','−0.2','0','+0.2','+0.4'])
        ax.tick_params(axis='x',length=0,pad=8,colors=muted)
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis='x',color=rule,lw=.8,zorder=0)
        ax.axvline(0,color=muted,lw=1.15,zorder=1)
        ax.axhline(4.5,color=rule,lw=.7)
        for i,(arm,name) in enumerate(ARMS):
            entry = panel['delta'][arm+'-v7']
            value = entry['mean']
            low,high = entry['ci95']
            if not j:
                ax.text(-.915,i,name,transform=ax.get_yaxis_transform(),
                        color=ink,va='center',size=12,weight='bold' if i>=5 else 'normal')
            ax.plot([low,high],[i,i],color=color,lw=2.4,solid_capstyle='round')
            ax.plot(value,i,'o',color=color,ms=8,mec='white',mew=1.1)
            ax.text(1.055,i,f'{value:+.3f}'.replace('-','−'),transform=ax.get_yaxis_transform(),
                    va='center',color=ink,size=10.5,weight='bold' if i>=5 else 'normal')
    fig.text(.03,.092,'Left of zero means lower error. Lines show paired 95% bootstrap intervals across adults.',
             size=11.5,color=ink)
    fig.text(.03,.042,'Five held-out folds on one studio cohort with Tanita BIA readings. The same adult can appear in both panels.',
             size=10.5,color=muted)
    path = folder/'comparison.svg'
    fig.savefig(path,metadata={'Date':None,'Title':'Studio error relative to v7'})
    path.write_text(''.join(line.rstrip()+'\n' for line in path.read_text().splitlines()))
    if preview:
        fig.savefig(folder/'comparison.png',dpi=100)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=DEFAULT)
    parser.add_argument('--preview',action='store_true')
    opts = parser.parse_args()
    with TemporaryDirectory() as folder:
        os.environ['MPLCONFIGDIR'] = folder
        plot(opts.results,opts.preview)
