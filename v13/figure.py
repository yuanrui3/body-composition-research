"""Render only aggregate v13 results and the coordinatewise median 3D shape."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from . import shape

HERE=Path(__file__).resolve().parent/'results'
INK,NOTE,A,B='#112e44','#506779','#006f69','#3e5c9b'


def draw():
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams['svg.hashsalt']='v13-3d'
    import matplotlib.pyplot as plt
    r=json.loads((HERE/'study.json').read_text())
    g=json.loads((HERE/'geometry.json').read_text())
    main=r['variants']['canonical']
    fig=plt.figure(figsize=(12,6.4),facecolor='white')
    def label(x,y,s,size=10,color=INK,bold=False,align='left'):
        fig.text(x,y,s,fontsize=size,color=color,ha=align,va='center',
                 fontweight='bold' if bold else 'normal')
    label(.035,.94,'Does pose-normalized 3D shape improve v10?',20,bold=True)
    label(.035,.88,'Studio turns   /   Tanita BIA reference   /   Mean absolute error in body-fat percentage points',11,NOTE)
    if 'median_diameters' in g:
        d=np.array(g['median_diameters'])
        verts,_=shape.mesh(d)
        rings=verts[:-2].reshape(len(d),64,3)
        rings=np.concatenate((rings,rings[:,:1]),axis=1)
        obj=fig.add_axes([.005,.273,.297,.55],projection='3d',proj_type='ortho',
                         computed_zorder=False)
        obj.view_init(elev=17,azim=-56)
        obj.set_box_aspect([np.ptp(verts[:,0]),np.ptp(verts[:,2]),np.ptp(verts[:,1])],zoom=1.15)
        obj.plot_surface(rings[:,:,0],rings[:,:,2],-rings[:,:,1],rstride=1,cstride=1,
                         color='#7fcac2',alpha=.96,edgecolor='none',shade=True,zorder=1)
        az=np.deg2rad(-56)
        for j,ring in enumerate(rings):
            # Draw the visible half of each elliptical section in the chart camera.
            mid=np.arctan2(np.sin(az)/d[j,1],np.cos(az)/d[j,0])
            phi=mid+np.linspace(-np.pi/2,np.pi/2,80)
            arc=np.column_stack([d[j,0]*np.cos(phi)/2,np.full_like(phi,ring[0,1]),
                                 d[j,1]*np.sin(phi)/2])
            obj.plot(arc[:,0],arc[:,2],-arc[:,1],color='#dbf7f2' if j in (2,3,4,7,8) else '#b3cacb',
                     lw=1.2,alpha=.95,zorder=2)
        obj.set_axis_off()
        label(.153,.791,'Median trunk shape',12,INK,True,'center')
        label(.153,.274,f"{g['mesh_count']} of 106 reconstructed",10,INK,True,'center')
        label(.153,.234,'Nine sections from torso to hips',9,NOTE,False,'center')
    label(.321,.785,'v10-supported sessions',11,A,True)
    label(.321,.423,'Sessions where the 3D correction was applied',11,A,True)
    for x,t in [(.45,'Adults'),(.52,'v10'),(.59,'v13'),(.718,'Paired change'),(.892,'Change [95% interval]')]:
        label(x,.716,t,10,NOTE,True,'center')
    entries=[]
    for group,y in [('women',.64),('all',.567),('men',.494)]:
        entries.append((group,main['all_supported'][group],y))
    for group,y in [('women',.35),('all',.28),('men',.21)]:
        entries.append((group,main['shape_used'][group],y))
    lim=max([.15]+[abs(v) for _,row,_ in entries if 'change' in row for v in row['change']['ci95']])
    lim=np.ceil(10*lim)/10
    ax=fig.add_axes([.639,.176,.156,.505])
    ax.set(ylim=(.176,.681),xlim=(-lim*1.1,lim*1.1),yticks=[])
    ax.spines[:].set_visible(False)
    ax.set_xticks([-lim,0,lim])
    ax.tick_params(length=0,labelsize=9,labelcolor=NOTE)
    ax.axvline(0,ls='--',color='#91a4b0',lw=1)
    for group,row,y in entries:
        bold=group=='women'
        label(.321,y,group.capitalize(),11,INK,bold)
        label(.45,y,str(row['n']),11,INK,bold,'center')
        if 'change' not in row:
            continue
        for i,k in enumerate(('v10','v13')):
            label(.52+.07*i,y,f"{row['scores'][k]['mae']:.3f}",10,INK,bold,'center')
        c=row['change']
        lo,hi=c['ci95']
        color=A if bold else B
        ax.plot([lo,hi],[y,y],lw=2,color=color,solid_capstyle='round')
        ax.scatter(c['mean'],y,s=31,marker='D',color=color,zorder=3)
        label(.892,y,f"{c['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}]".replace('-','−'),9.3,color,bold,'center')
    label(.731,.104,'Lower error with v13      ←      0      →      Higher error with v13',9,NOTE,False,'center')
    label(.035,.045,'The first panel retains v10 when the shape is unsupported. Intervals resample adults and hold fitted predictions fixed.',9.5,NOTE)
    svg=HERE/'comparison.svg'
    fig.savefig(svg,metadata={'Date':None})
    svg.write_text(''.join(line.rstrip()+'\n' for line in svg.read_text().splitlines()))
    fig.savefig(HERE/'comparison.png',dpi=140)
    plt.close(fig)


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        os.environ['MPLCONFIGDIR']=tmp
        draw()
