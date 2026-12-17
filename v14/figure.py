"""Render a model comparison and paired uncertainty using aggregate results only."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent/'results'
INK, MUTED, GREEN, NAVY = '#132e42', '#506579', '#00695f', '#3654a3'


def draw():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    matplotlib.rcParams.update({'svg.hashsalt': 'v14-studio', 'svg.fonttype': 'none',
                                'font.family': 'DejaVu Sans'})
    report = json.loads((HERE/'study.json').read_text())
    data = report['matched']
    groups = ['women', 'all', 'men']
    fig = plt.figure(figsize=(12, 7.25), facecolor='white')

    def label(x, y, s, size=10, color=INK, bold=False, align='left'):
        fig.text(x, y, s, fontsize=size, color=color, ha=align, va='center',
                 fontweight='bold' if bold else 'normal')

    def band(y, height, color):
        fig.add_artist(Rectangle((.035, y), .93, height, color=color, lw=0,
                                 transform=fig.transFigure, zorder=-1))

    label(.043, .938, 'Does 3D shape add information beyond age, sex, height and weight?', 18, INK, True)
    label(.043, .884, 'Studio turns   /   Five held-out folds   /   Mean absolute error against Tanita BIA in body-fat percentage points', 11, MUTED)
    rows = [('v10', 'v10 images'), ('records', 'Records alone'), ('v14', 'v14   ·   3D shape + records'),
            ('v10_records', 'v10 + records'), ('v10_records_shape', 'v10 + records + 3D shape')]
    columns = [.546, .731, .893]
    label(.047, .79, 'Model inputs', 11, MUTED, True)
    for x, g, t in zip(columns, groups, ('Women', 'All adults', 'Men')):
        label(x, .79, f"{t}  ({data[g]['n']})", 11, MUTED, True, 'center')
    band(.767, .002, '#c4d4db')
    for i, (k, tag) in enumerate(rows):
        y = .737-i*.055
        primary = k == 'v14'
        if primary:
            band(y-.026, .052, '#e3f3ef')
        color = GREEN if primary else INK
        label(.047, y, tag, 11, color, primary)
        for x, g in zip(columns, groups):
            label(x, y, f"{data[g]['scores'][k]['mae']:.2f}", 11.5, color, primary, 'center')
    band(.479, .002, '#c4d4db')
    label(.047, .433, 'Change in error with v14', 12, INK, True)
    label(.305, .433, 'Lower with v14', 10, GREEN, True)
    label(.692, .433, 'Higher with v14', 10, MUTED, False, 'right')
    label(.839, .433, 'Mean  [95% interval]', 10, MUTED, True, 'center')
    pairs = [('records', GREEN, 'vs records'), ('v10', NAVY, 'vs v10')]
    items = [(g, k, color, tag, data[g]['change']['v14_minus_'+k])
             for g in groups for k, color, tag in pairs]
    limit = max(abs(x) for *_, c in items for x in c['ci95'])*1.08
    ax = fig.add_axes([.305, .120, .387, .278])
    ax.set(xlim=(-limit, limit), ylim=(0, 1))
    ax.axvline(0, color='#83969f', lw=1)
    ax.axis('off')
    for i, (g, k, color, tag, c) in enumerate(items):
        y = .374 - (i//2)*.096 - (i%2)*.041
        z = (y-.120)/.278
        if not i % 2:
            label(.047, y-.02, {'women':'Women', 'all':'All adults', 'men':'Men'}[g], 10.5, INK, True)
        label(.164, y, tag, 10, color)
        lo, hi = c['ci95']
        ax.plot([lo, hi], [z, z], color=color, lw=2.1, solid_capstyle='round')
        ax.scatter(c['mean'], z, s=32, marker='D', zorder=3, color=color)
        label(.839, y, f"{c['mean']:+.2f}   [{lo:+.2f}, {hi:+.2f}]".replace('-', '−'),
              10, color, False, 'center')
    label(.4985, .097, '0', 9, MUTED, False, 'center')
    label(.047, .047, 'Same adults in every row. Intervals use 4,000 paired resamples with predictions fixed. The vertical line marks no change.', 9.5, MUTED)
    svg = HERE/'comparison.svg'
    fig.savefig(svg, metadata={'Date': None})
    svg.write_text(''.join(line.rstrip()+'\n' for line in svg.read_text().splitlines()))
    fig.savefig(HERE/'comparison.png', dpi=135)
    plt.close(fig)


if __name__ == '__main__':
    with TemporaryDirectory() as tmp:
        os.environ['MPLCONFIGDIR'] = tmp
        draw()
