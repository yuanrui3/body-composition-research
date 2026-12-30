"""Build the public comparison graphic from group statistics alone."""
from pathlib import Path
import json
from html import escape
import sys

here = Path(__file__).resolve().parent
data = json.loads((here/'results.json').read_text())
ink,sub,old,new='#15324a','#415f72','#58728c','#007563'
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="518" viewBox="0 0 1060 518" role="img" aria-labelledby="title desc">',
     '<title id="title">The effect of v21 on studio error and sensitivity</title>',
     '<desc id="desc">Full-model sensitivity decreased, upper-crop sensitivity increased, and neither version accepted a field image.</desc>',
     '<rect width="1060" height="518" fill="#ffffff"/>']

def text(x,y,s,size=18,color=ink,weight=400):
    svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}">{escape(str(s))}</text>')

def bar(x,y,w,h,color):
    svg.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" fill="{color}" rx="3"/>')

text(32,43,'What changed with v21?',31,ink,700)
text(32,76,'Mean absolute error and shift in percentage points. Smaller values are better.',19,sub)
for i,c in enumerate((old,new)):
    bar(806+104*i,28,24,14,c)
    text(839+104*i,42,'v'+str(20+i),19,c,700)
for j,(key,label,metric) in enumerate([
    ('full','Standard studio error','paired'),
    ('upper','Upper crop error','paired'),
    ('full','Full model shift','stress'),
    ('upper','Upper crop shift','stress')]):
    r=data[key][metric]['all']
    vals=[r[m]['mae'] for m in ('v20','v21')] if metric=='paired' else r['drift']
    y=103+j*80
    text(32,y+20,label,20,ink,700)
    text(32,y+45,f"{r['n']} adults",17,sub)
    for i,v in enumerate(vals):
        color=(old,new)[i]
        bar(308,y+27*i,135*v,17,color)
        text(319+135*v,y+15+27*i,f'{v:.2f}',18,color,700)
bar(32,416,995,1,'#c5d3dc')
text(32,449,'Shift measures how much the output moved after simulated changes to lighting and framing.',18,sub)
a=data['field']
assert a['v20']['repeated']==a['v21']['repeated']==0
text(32,490,f"Field photos   /   {a['geometry']} of {a['n']} passed repeat geometry checks. Neither model accepted any.",20,ink,700)
svg.append('</svg>')
content='\n'.join(svg)+'\n'
path=here/'summary.svg'
if '--check' in sys.argv:
    assert content==path.read_text(), 'Regenerate with python v21/summary.py'
else:
    path.write_text(content)
