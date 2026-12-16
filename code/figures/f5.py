"""Render complete profiles and the distance comparisons for manuscript Figure 5."""
import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.ticker import MultipleLocator
from PIL import Image
from correlation import IDS, BASIN_COUNTS, GAMMA, prepare_data, require
from f4 import COLORS as colors

labels = [f'B{i}' for i in range(1,11)]
DOT_AREA_SCALE = 195.0
LONGEST_PX = 2400
DPI = 300

BASE = '#252B33'; LIGHT = '#EEF1F4'; BORDER = '#C9D0D7'; GRID = '#D9DEE3'; SUBTLE = '#5B646C'


def save_2400_300(fig, path):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=600, facecolor='white', bbox_inches='tight', pad_inches=.08,
                metadata={'Software':'REFIT exact data matplotlib'})
    buf.seek(0)
    with Image.open(buf) as im:
        im.load()
        w,h = im.size
        scale = LONGEST_PX / max(w,h)
        new_size = (int(round(w*scale)), int(round(h*scale)))
        out = im.resize(new_size, Image.Resampling.LANCZOS)
        out.save(path, format='PNG', dpi=(DPI,DPI))
        return {'size_px': new_size, 'dpi': DPI}


def draw_panel_a(ax, mv):
    for j in range(10):
        ax.scatter(np.full(10, j), np.arange(10), s=mv[:,j]*DOT_AREA_SCALE,
                   c=colors[j], edgecolor='#303237', linewidth=.47, alpha=.90, zorder=3)
    ax.add_patch(patches.Rectangle((-.5,.5), 10, 1, fill=False, edgecolor='#A35E16', lw=1.7, zorder=4))
    ax.set_xlim(-.65, 9.65); ax.set_ylim(9.55, -.55)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xticks(np.arange(10), labels); ax.set_yticks(np.arange(10), labels)
    ax.set_xlabel('Destination Basin'); ax.set_ylabel('Starting Basin')
    ax.set_xticks(np.arange(-.5, 10, .999999), minor=True)
    ax.set_yticks(np.arange(-.5, 10, .999999), minor=True)
    ax.grid(which='minor', color=GRID, linewidth=.45, zorder=0)
    ax.tick_params(which='minor', bottom=False, left=False)
    ax.set_title('Complete Successor Matrix', loc='left', fontsize=12.5, color=BASE, pad=7)


def draw_panel_b(ax, mv):
    b2 = mv[1,:]
    bars = ax.bar(np.arange(10), b2, color=colors, edgecolor='#2F3236', linewidth=.65, width=.74, zorder=3)
    ax.set_xticks(np.arange(10), labels); ax.set_xlim(-.65, 9.65)
    ax.set_ylim(0, max(mv.max()*1.10, 3.05))
    ax.set_ylabel('Successor Value'); ax.set_xlabel('Destination Basin')
    ax.spines[['top','right']].set_visible(False)
    ax.yaxis.set_major_locator(MultipleLocator(.5))
    ax.yaxis.grid(True, color='#DDE2E5', linewidth=.55, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title('Complete B2 Successor Profile', loc='left', fontsize=12.5, color=BASE, pad=7)
    assert len(bars)==10


GEO_COLORS={4:'#202020',10:'#858585',13:'#FFFFFF'}
GEO_EDGE='#303030'
BLUE='#357DA4'
LINE='#60646A'
GRAY='#61666C'
LIGHT='#ECEFF1'

def draw_summary(panel, target):
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    yc = np.array([4.45,3.40,2.35,.92,-.13])
    split = {4:.15,10:0,13:-.15}
    for i,aid in enumerate(IDS):
        rows = panel[panel.assignment_id==aid]
        for r in rows.itertuples():
            g = r.geometry_D
            ax.scatter(r.pearson_r,yc[i]+split[g],s=51,facecolor=GEO_COLORS[g],
                       edgecolor=GEO_EDGE,linewidth=.85,zorder=3)
        if rows.supported_across_geometries.all():
            ax.text(.965,yc[i],'*',fontsize=15,weight='bold',ha='center',va='center',color='#30343A')
    ax.axhline(1.64,color='#C2C6CA',linewidth=.85,linestyle='--')
    ax.set_yticks(yc,[f'{aid[1]}-D, {k} Basins' for aid,k in zip(IDS,BASIN_COUNTS)])
    ax.set_ylim(-.76,5.05)
    ax.set_xlim(0,1.04)
    ax.set_xticks([0,.2,.4,.6,.8,1.0])
    ax.set_xlabel('Representational–Successor Pearson $r$')
    ax.set_title('Correspondence Across Basin Solutions',pad=14)
    ax.spines[['right','top']].set_visible(False)
    ax.tick_params(axis='y',length=0,pad=8)
    ax.set_axisbelow(True)
    ax.xaxis.grid(color='#E3E6E8',linewidth=.6)
    ax.text(.02,4.94,'Fitted in 4-D',fontsize=8.8,color=GRAY,va='top')
    ax.text(.02,1.54,'Fitted in Dim0 × Dim3',fontsize=8.8,color=GRAY,va='top')
    handles=[plt.Line2D([],[],marker='o',markerfacecolor=GEO_COLORS[d],
             markeredgecolor=GEO_EDGE,markeredgewidth=.85,linestyle='',markersize=7,
             label=f'{d}-D MCA') for d in (4,10,13)]
    ax.legend(handles=handles,loc='lower left',frameon=False,fontsize=8.5,handletextpad=.3)
    save_2400_300(fig,target)
    plt.close(fig)


def draw_pairs(g, row, k, target):
    pairs = pd.read_csv(g/'pairs_D4_full_profile.csv',float_precision='round_trip')
    x = pairs.geometry_distance.to_numpy()
    y = pairs.predictive_distance.to_numpy()
    require(len(x)==row.n_pairs==k*(k-1)//2, 'Basin pair count differs')
    require(abs(np.corrcoef(x,y)[0,1]-row.pearson_r)<1e-12, 'Pairwise correlation differs')
    require(y.min()>=1 and y.max()<=2.5, 'Distances would be clipped')
    fig, axis = plt.subplots(figsize=(5.8, 3.15))
    annotation_text=f'{k} Basins\n$r$ = {row.pearson_r:.3f}, $p$ = {row.two_sided_common_label_permutation_p:.3f}'
    y_label=f'{k}-D Successor-Profile Distance'
    y_min,y_max=1,2.5
    slope,intercept=np.polyfit(x,y,1)
    xx=np.array([x.min(),x.max()])
    axis.scatter(x,y,s=34,color=BLUE,edgecolors='white',linewidth=.45,alpha=.94,zorder=3)
    axis.plot(xx,intercept+slope*xx,color=LINE,lw=1.05,zorder=2)
    axis.set_xlabel('4-D Basin Centroid Distance')
    axis.set_ylabel(y_label)
    axis.spines[['right','top']].set_visible(False)
    axis.set_xlim(0,max(x)*1.1)
    axis.set_ylim(y_min,y_max)
    axis.tick_params(length=3)
    axis.text(.04,.96,annotation_text,transform=axis.transAxes,ha='left',va='top',fontsize=10.6)

    save_2400_300(fig,target)
    plt.close(fig)


def build(outputs, out):
    local=outputs/'downstream/local'
    pc=outputs/'cross_solution/partial_conjunction'
    targets=out/'main'
    plot=out/'plot_data'
    paths={'successor_correlations':local/'comparisons/successor_geometry_all_assignments.csv',
           'assignment_overview':local/'comparisons/assignment_overview.csv',
           'cross_solution_components':pc/'component_results.csv',
           'across_geometry_holm':pc/'assignment_holm_results.csv'}
    panel=prepare_data(paths,np,pd)
    supported=panel.loc[panel.supported_across_geometries,'assignment_id'].unique().tolist()
    require(supported==[IDS[2],IDS[4]], 'Check precision and the Holm-adjusted solution decisions')
    panel.to_csv(plot/'Figure5C_15_correlations.csv',index=False)
    m=local/IDS[0]
    M=pd.read_csv(m/'geometry_090/successor_matrix.csv',index_col=0,float_precision='round_trip')
    P=pd.read_csv(m/'inputs/transition_probabilities_empirical.csv',index_col=0,float_precision='round_trip')
    require(list(M.index)==list(M.columns)==list(P.index)==list(P.columns)==labels,'Basin label order differs')
    mv,pv=M.to_numpy(float),P.to_numpy(float)
    require(np.allclose(pv.sum(1),1,rtol=0,atol=1e-12),'Transition row sums')
    require(np.max(np.abs((np.eye(10)-GAMMA*pv)@mv-np.eye(10)))<1e-11,'Successor inverse residual')
    step0=0.0
    step1=GAMMA*pv[1,0]
    step2=GAMMA**2*(pv@pv)[1,0]
    tail=mv[1,0]-(step0+step1+step2)
    require(abs(tail-GAMMA**3*(pv@pv@pv@mv)[1,0])<1e-12,'B2 to B1 decomposition')
    pd.DataFrame([dict(start='B2',destination='B1',gamma=GAMMA,step_0=step0,step_1=step1,
                       step_2=step2,steps_3_onward=tail,total=mv[1,0])]).to_csv(plot/'B2_to_B1.csv',index=False)
    M.loc[['B2']].to_csv(plot/'Figure5B_B2_profile.csv')
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,
                         'axes.linewidth':.65,'xtick.labelsize':9,'ytick.labelsize':9}):
        for name, size, fn in [('Figure5A_successor_matrix.png',(8.0,7.4),draw_panel_a),
                               ('Figure5B_B2_profile.png',(7.4,5.8),draw_panel_b)]:
            fig=plt.figure(figsize=size)
            fn(fig.add_axes([.08,.12,.88,.80]),mv)
            save_2400_300(fig,targets/name)
            plt.close(fig)
        draw_summary(panel,targets/'Figure5C_all_solutions.png')
        for i,pos in [(0,'upper'),(2,'lower')]:
            k=BASIN_COUNTS[i]
            row=panel[(panel.assignment_id==IDS[i])&(panel.geometry_D==4)].iloc[0]
            draw_pairs(local/IDS[i]/'geometry_090',row,k,targets/f'Figure5D_{pos}_{k}B.png')
