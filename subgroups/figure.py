"""Draw the aggregate figure from public-safe summaries, without participant records."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
INK, GRAY, TEAL, ORANGE, NAVY = '#14293B', '#4C6575', '#00766D', '#B54B1C', '#35559A'


def render():
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams['svg.hashsalt'] = 'body-composition-subgroup-audit'
    import matplotlib.pyplot as plt

    images = json.loads((HERE/'results.json').read_text())['studies']
    nhanes = json.loads((HERE.parent/'subgroup_nhanes/results.json').read_text())
    fig = plt.figure(figsize=(10.4, 9.9), facecolor='white')
    def label(x, y, s, size=11, color=INK, bold=False, align='left'):
        fig.text(x, y, s, va='center', ha=align, fontsize=size, color=color,
                 fontweight='bold' if bold else 'regular')
    def rule(y):
        fig.add_artist(plt.Line2D([.044, .955], [y, y], color='#D8E2EB', linewidth=1))
    label(.045, .953, 'Who gets overestimated or underestimated?', 19, bold=True)
    label(.045, .914, 'Mean prediction minus reference, in body-fat percentage points. Lines show 95% intervals.', 11, GRAY)
    label(.045, .862, '01    Studio portrait crops', 14, bold=True)
    label(.045, .83, 'v9 camera model  /  94 adults  /  bioimpedance reference', 10, GRAY)
    label(.736, .857, '●  Female', 11, TEAL, True)
    label(.857, .857, '◆  Male', 11, ORANGE, True)
    label(.045, .637, '02    Walking silhouettes', 14, bold=True)
    label(.045, .605, 'Separate model at usual speed  /  382 adults  /  bioimpedance reference', 10, GRAY)
    label(.045, .391, '03    Reported race and Hispanic origin', 14, bold=True)
    label(.045, .36, 'NHANES size, age and sex model  /  2,426 adults  /  DXA reference  /  no images', 10, GRAY)
    def panel(top, bottom, rows, limit, ticks):
        ax = fig.add_axes([.355, bottom, .428, top-bottom])
        ax.set_xlim(-limit, limit)
        ax.set_ylim(len(rows)-.5, -.5)
        ax.set_yticks([])
        ax.set_xticks(ticks)
        ax.tick_params(axis='x', labelsize=9, colors=GRAY, length=0, pad=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for t in ticks:
            ax.axvline(t, lw=1.15 if not t else .7, color='#879DAE' if not t else '#E6EDF2', zorder=0)
        for i, (name, n, entries) in enumerate(rows):
            def cell(x, y, text, color=INK, align='left', size=11):
                ax.text(x, y, text, transform=ax.get_yaxis_transform(), color=color, ha=align,
                        va='center', fontsize=size)
            cell(-.725, i, name)
            cell(-.055, i, n, GRAY, 'right', 9)
            for v, offset, x, color, marker in entries:
                mean, (lo, hi) = v['mean'], v['ci95']
                ax.plot([lo, hi], [i+offset]*2, color=color, lw=1.85, solid_capstyle='round')
                ax.scatter(mean, i+offset, color=color, s=51, ec='white', linewidths=.7, zorder=3, marker=marker)
                cell(x, i, f'{mean:+.2f}'.replace('-', '−'), color, 'right')
    for key, top, bottom, bins in [('crop', .805, .722, ('18-24','25-40')),
                                   ('UGS', .58, .475, ('19-34','35-49','50-64'))]:
        source = images[key]['groups']
        rows = []
        for b in bins:
            f, m = [source[b+'_'+s] for s in ('female','male')]
            rows.append(('Ages '+b.replace('-', '–'), f"{f['scored']} F  /  {m['scored']} M",
                         [(f['bias'], -.14, 1.19, TEAL, 'o'), (m['bias'], .14, 1.4, ORANGE, 'D')]))
        panel(top, bottom, rows, 6, range(-6, 7, 2))
    rows = [(k.replace('Other, including multiracial','Other or multiracial'), f"n = {v['retained']}",
             [(v['size_age_sex']['bias'], 0, 1.4, NAVY, 'o')])
            for k, v in nhanes['race_and_hispanic_origin'].items()]
    panel(.33, .132, rows, 2.5, range(-2, 3))
    for y in (.675, .429, .084):
        rule(y)
    label(.045, .059, 'Negative values mean underestimation. The horizontal scale changes in the NHANES panel.', 10, GRAY)
    label(.045, .035, 'The image cohorts lack race and ethnicity labels. Intervals are exploratory and conditional on fitted models.', 10, GRAY)
    fig.savefig(HERE/'bias.png', dpi=155, metadata={'Software': 'Body composition subgroup audit'})
    svg = HERE/'bias.svg'
    fig.savefig(svg, metadata={'Date': None, 'Title': 'Average signed error by recorded group'})
    svg.write_text(''.join(line.rstrip()+'\n' for line in svg.read_text().splitlines()))
    plt.close(fig)


if __name__ == '__main__':
    with TemporaryDirectory() as cache:
        os.environ['MPLCONFIGDIR'] = cache
        render()
