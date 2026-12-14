"""Plot the verified aggregate comparisons in women. Reads no participant files."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
INK, MUTED, A, B, C = '#162E41', '#476175', '#006D68', '#405DA2', '#9C541C'


def chart():
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams['svg.hashsalt'] = 'v10-women'
    import matplotlib.pyplot as plt

    studio = json.loads((HERE/'results/study.json').read_text())['full']
    walk = json.loads((HERE/'walk/results.json').read_text())['by_speed']
    drift = json.loads((HERE/'change/framing.json').read_text())['women']
    fig = plt.figure(figsize=(10.2, 8.2), facecolor='white')

    def title(x, y, s, size, color=INK, bold=False, align='left'):
        fig.text(x, y, s, va='center', ha=align, size=size, color=color, weight='bold' if bold else 'normal')

    title(.042, .952, 'Do more views of the hips and thighs help women?', 18, bold=True)
    title(.043, .904, 'Mean change in absolute error against bioimpedance, in percentage points. Lines show 95% intervals.', 10, MUTED)
    title(.043, .846, 'Studio frames from one visit', 13, A, True)
    title(.451, .846, 'Lower error', 10, MUTED)
    title(.723, .846, 'Higher error', 10, MUTED, align='right')
    title(.95, .846, 'Change  [95% interval]', 10, MUTED, align='right')

    def panel(top, bottom, cases, color):
        ax = fig.add_axes([.45, bottom, .28, top-bottom])
        ax.set_xlim(-.83, .51)
        ax.set_ylim(len(cases)-.5, -.5)
        ax.set_yticks([])
        ax.set_xticks([-.8, -.4, 0, .4])
        ax.tick_params(axis='x', labelsize=9, length=0, pad=5, colors=MUTED)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for x in [-.8, -.4, 0, .4]:
            ax.axvline(x, color='#A1B1BD' if not x else '#E0E8ED', lw=1.2 if not x else .8)
        for i, (name, n, d) in enumerate(cases):
            y = top-(i+.5)*(top-bottom)/len(cases)
            mean, (lo, hi) = d['mean'], d['ci95']
            title(.043, y, name, 10.5)
            title(.416, y, 'n = '+str(n), 9, MUTED, align='right')
            ax.plot([lo, hi], [i, i], lw=2, color=color, solid_capstyle='round')
            ax.scatter(mean, i, color=color, s=66, ec='white', lw=.8, zorder=3)
            value = '0.00' if abs(mean) < .005 else f'{mean:+.2f}'
            title(.951, y, f'{value}  [{lo:+.2f}, {hi:+.2f}]'.replace('-', '−'), 10.5, color, align='right')

    main = studio['all']['supported']['women']
    pair = studio['first_two']['supported']['women']
    shared = studio['all']['shared_with_single']['women']
    panel(.817, .56, [
        ('Add hips to v9', main['n'], main['change']['hip_minus_v9']),
        ('Add thighs to v9', main['n'], main['change']['thigh_minus_v9']),
        ('Add both regions to v9', main['n'], main['change']['both_minus_v9']),
        ('Add both using just two frames', pair['n'], pair['change']['both_minus_v9']),
        ('Multiple vs one lower-body view', shared['n'], shared['change']['both_minus_single_lower'])], A)
    title(.043, .486, 'Walking silhouettes with a separately fitted model', 13, B, True)
    cases = []
    for speed, name in [('UGS', 'Usual'), ('FGS', 'Fast')]:
        d = walk[speed]
        n = d['paired']['women']
        cases += [(name+' speed, middle frames', n, d['still']['women']['change']['both minus torso']),
                  (name+' speed, eight timings', n, d['timing_sensitivity']['women']['change'])]
    panel(.455, .25, cases, B)
    fig.add_artist(plt.Line2D([.043, .95], [.187, .187], color='#CFDDE4', linewidth=1))
    title(.043, .149, 'Framing consistency within one recording', 13, C, True)
    v = drift['mean_absolute_drift']
    title(.043, .105, f"Among {drift['n']} women, two frames at each end drifted by {v['pair_matched']:.2f} points with consistent framing"
          + f" and {v['pair_switched']:.2f} after switching crops.", 10.5)
    title(.043, .056, 'This measures repeatability. No local cohort had photos and DXA readings from two visits.', 10.5, MUTED)
    fig.savefig(HERE/'results/women.png', dpi=150, metadata={'Software': 'v10'})
    svg = HERE/'results/women.svg'
    fig.savefig(svg, metadata={'Date': None, 'Title': 'Women and lower-body measurements in v10'})
    svg.write_text(''.join(line.rstrip()+'\n' for line in svg.read_text().splitlines()))
    plt.close(fig)


if __name__ == '__main__':
    with TemporaryDirectory() as cache:
        os.environ['MPLCONFIGDIR'] = cache
        chart()
