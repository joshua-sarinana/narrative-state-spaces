"""Export individual manuscript and supplementary panels from computed results."""
from pathlib import Path
import argparse,hashlib,json,shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path as MplPath
from matplotlib.patches import FancyArrowPatch,Rectangle,Polygon,Ellipse
from scipy.ndimage import gaussian_filter
from scipy.spatial import ConvexHull
from PIL import Image
import f2,f3,f4,f5,correlation,supplementary
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/figures'
MAIN='D4_K10_L9_U47'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def prepare():
    specs=json.loads(Path(__file__).with_name('source_paths.json').read_text())
    for name,spec in specs.items():
        folder=ROOT/'outputs/figure_sources'/name;folder.mkdir(parents=True,exist_ok=True);manifest={'files':{}}
        for role,relative in spec['files'].items():
            source=ROOT/relative
            if not source.is_file():raise FileNotFoundError(f'Missing computed figure input: {relative}')
            if spec['kind']=='canonical':manifest['files'][role]={'path_from_0_REFIT':relative,'sha256':sha(source)}
            else:
                target=folder/'inputs'/role;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
                manifest['files'][role]={'sha256':sha(source),'source':{'source_path':relative},'canonical_path_from_0_REFIT':relative}
        where=folder/'sources.json' if spec['kind']=='canonical' else folder/'inputs'/('provenance.json' if name=='f4' else 'sources.json')
        where.write_text(json.dumps(manifest,indent=2)+'\n')
    for m in [f2,f3,f4]:
        for k,v in dict(np=np,pd=pd,plt=plt,matplotlib=matplotlib,gaussian_filter=gaussian_filter,ConvexHull=ConvexHull,Polygon=Polygon,Ellipse=Ellipse,Image=Image,FontProperties=FontProperties,MplPath=MplPath,FancyArrowPatch=FancyArrowPatch,Rectangle=Rectangle,patheffects=patheffects).items():setattr(m,k,v)
def single(path,draw,dpi,size=(5.8,4.7)):
    path.parent.mkdir(parents=True,exist_ok=True);fig,ax=plt.subplots(figsize=size,layout='constrained');draw(ax)
    fig.savefig(path,dpi=dpi,facecolor='white');plt.close(fig)

def selection(paths, target):
    a = ROOT/'outputs/assignments/results'
    eligible = pd.read_csv(paths['screen'])
    counts = [int(supplementary.truth(eligible.eligible).sum()),
              len(pd.read_csv(a/'Pilot_Configurations.csv')),
              len(pd.read_csv(a/'Validation_Configurations.csv')),
              len(pd.read_csv(paths['selected']))]
    if counts != [2030,31,8,5]:
        raise ValueError('Check the selection counts in Figure 3A')
    diag = {aid:pd.read_csv(paths['diagnostic_'+aid]) for aid in correlation.IDS}
    if any(d.n_events.sum()!=256 or d.outgoing.sum()!=251 for d in diag.values()):
        raise ValueError('Figure 3A support changed')
    pd.DataFrame({'stage':['eligible','pilot','assessment','retained'],
                  'n':counts}).to_csv(OUT/'plot_data/Figure3A_selection.csv',index=False)
    fig=plt.figure(figsize=(7.9,6.9))
    ax=fig.add_axes([.226,.12,.746,.565])
    supplementary.draw_occupancy(ax,diag)
    flow=fig.add_axes([.175,.779,.81,.2])
    flow.set(xlim=(0,4),ylim=(0,1))
    flow.axis('off')
    words=['Eligible\nconfigurations','Pilot\ncandidates','Candidates for\nassessment','Retained\nsolutions']
    for i,(n,word) in enumerate(zip(counts,words)):
        flow.text(i+.5,.42,f'{n:,}\n{word}',va='center',ha='center',fontsize=9,
                  bbox=dict(boxstyle='round,pad=.6',fc='white',ec='#303436',lw=.8))
    for i,word in enumerate(['Geometric\nscreening','Assignment stability\nand refinement','Stability ranking\nand diversity']):
        flow.text(i+1,.97,word,ha='center',va='top',fontsize=8)
        flow.annotate('',(i+1.15,.42),(i+.85,.42),arrowprops=dict(arrowstyle='->',lw=.8))
    fig.savefig(target,dpi=450,facecolor='white')
    plt.close(fig)


def similarity(primary, target):
    names=['Feature-Profile Similarity','Routing-Profile Similarity']
    fields=['feature_profile_similarity_cosine','routing_profile_similarity_cosine']
    labs=[f'B{i}' for i in range(1,11)]
    mats=np.full((2,9,9),np.nan)
    for row in primary.itertuples():
        i,j=sorted((labs.index(row.basin_a),labs.index(row.basin_b)))
        if i==j or np.isfinite(mats[:,j-1,i]).any():
            raise ValueError('Unexpected Figure 3C pair')
        mats[:,j-1,i]=[getattr(row,c) for c in fields]
    if not (len(primary)==45 and np.isfinite(mats).sum()==90 and
            np.nanmin(mats)>=0 and np.nanmax(mats)<=1+1e-12):
        raise ValueError('Unexpected matrix support')
    fig,axes=plt.subplots(1,2,figsize=(8.1,4.1),layout='constrained')
    fig.suptitle('Basin-State Similarity Matrices',fontsize=14)
    for ax,mat,title,field in zip(axes,mats,names,fields):
        image=ax.imshow(mat,cmap='viridis',vmin=0,vmax=1,interpolation='nearest')
        ax.set_xticks(range(9),labs[:-1],rotation=45)
        ax.set_yticks(range(9),labs[1:])
        ax.set_title(title,pad=10)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        pd.DataFrame(mat,index=labs[1:],columns=labs[:-1]).to_csv(OUT/'plot_data'/f'Figure3C_{field}.csv')
    fig.colorbar(image,ax=axes,shrink=.82,label='Cosine Similarity')
    fig.savefig(target,dpi=450,facecolor='white')
    plt.close(fig)


def supplementary_table(local):
    rows=[]
    for aid in correlation.IDS:
        g=local/aid/'geometry_090'
        v=pd.read_csv(g/'successor_pca_variance.csv',float_precision='round_trip')
        d=pd.read_csv(g/'geometry_diagnostics.csv',float_precision='round_trip').iloc[0]
        if d.n_permutations!=10000 or d.gamma!=0.9 or not np.isclose(
            v.variance_ratio.iloc[:2].sum(),v.cumulative_variance_ratio.iloc[1],atol=1e-12,rtol=0):
            raise ValueError('Check Table S4B inputs for '+aid)
        rows.append([aid,v.variance_ratio.iloc[0],v.variance_ratio.iloc[1],v.cumulative_variance_ratio.iloc[1],
                     d.procrustes_disparity,d.lower_tail_permutation_p,int(d.n_permutations)])
    t=pd.DataFrame(rows,columns=['assignment_id','successor_PC1_fraction','successor_PC2_fraction',
                                'cumulative_fraction','procrustes_disparity','lower_tail_p','permutations'])
    t.to_csv(OUT/'plot_data/Table_S4B.csv',index=False)
    t.to_csv(OUT/'plot_data/Table_S4B_display.csv',index=False,float_format='%.3f')


def finalize(renderer):
    main=sorted((OUT/'main').glob('*.png'))
    supp=sorted((OUT/'supplementary/panels').glob('*.png'))
    keys=sorted((OUT/'supplementary/keys').glob('*.png'))
    expected='2A 2B 2C 2D 3A 3B 3C 3D 4A 4B 4C 4D 4E 5A 5B 5C 5D 5D'.split()
    if [p.name.split('_')[0][6:] for p in main]!=expected:
        raise ValueError('Unexpected main panels. Use a clean output folder.')
    if sorted(p.name for p in supp)!=sorted(Path(r['file']).name for r in renderer.records) or len(supp)!=26:
        raise ValueError('Unexpected supplementary panels. Use a clean output folder.')
    metadata={}
    for p in main+supp+keys:
        with Image.open(p) as im:
            if max(im.size)!=2400 or any(abs(x-300)>.1 for x in im.info.get('dpi',(0,0))):
                size=tuple(round(2400*n/max(im.size)) for n in im.size)
                resized=im.resize(size,Image.Resampling.LANCZOS)
                resized.save(p,format='PNG',dpi=(300,300))
        with Image.open(p) as im:
            if im.format!='PNG' or max(im.size)!=2400 or any(abs(x-300)>.1 for x in im.info['dpi']):
                raise ValueError('PNG size or resolution differs for '+p.name)
            metadata[p.relative_to(OUT).as_posix()]={'pixels':list(im.size),'sha256':sha(p)}
            im.verify()
    def paths(items):return [p.relative_to(OUT).as_posix() for p in items]
    report={'main':paths(main),'supplementary':paths(supp),'keys':paths(keys),
            'panel_letters_embedded':False,'manual_assembly':'Figure 1 and final page composition are manual.',
            'ppi':300,'files':metadata}
    (OUT/'PANEL_MANIFEST.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'Verified {len(main)} main panels, {len(supp)} supplementary panels and {len(keys)} key.')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--dpi',type=int,choices=[300],default=300)
    a=ap.parse_args()
    prepare()
    (OUT/'main').mkdir(parents=True,exist_ok=True)
    (OUT/'plot_data').mkdir(exist_ok=True)
    paths={k:ROOT/v for k,v in json.loads(Path(__file__).with_name('supplementary_paths.json').read_text()).items()}
    print('Rendering Figure 2',flush=True)
    render_dpi=round(a.dpi*1.5)  # Downsample after rasterization.
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.linewidth':.65})
    events,links,pairs,summary,projections,manifest=f2.load_and_validate();field=f2.grid_and_flow(events,links)
    field[-1].to_csv(OUT/'plot_data/flow_grid_Dim0_Dim3.csv',index=False)
    single(OUT/'main/Figure2A_macro_projection.png',lambda ax:f2.draw_geometry(ax,events,letter=None),render_dpi)
    single(OUT/'main/Figure2C_observed_displacement.png',lambda ax:f2.draw_flow(ax,field,letter=None),render_dpi)
    expected=pd.read_csv(ROOT/'outputs/field_tests/flow_grid_Dim0_Dim3.csv')
    for dim in [0,3]:
        np.testing.assert_allclose(field[-1][f'mean_delta_Dim{dim}'],expected[f'observed_mean_delta_Dim{dim}'],rtol=0,atol=1e-12)
    velocities=[expected[f'null_expected_mean_delta_Dim{d}'].to_numpy().reshape(25,25) for d in [0,3]]
    expected_field=(field[0],field[1],field[2],velocities,field[4],field[5])
    def draw_expected(ax):
        f2.draw_flow(ax,expected_field,letter=None);ax.set_title('Shuffled Transition Field',loc='left',fontsize=10.5)
    single(OUT/'main/Figure2D_expected_displacement.png',draw_expected,render_dpi)
    effects=pd.read_csv(ROOT/'outputs/event_distance/participant_and_pooled_effects.csv')
    labels=[f'{p.replace("Participant ","P")}  ({n} links)' for p,n in zip(effects.participant,effects.links)]
    positions=np.r_[np.arange(5),6.1]
    with plt.rc_context({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False}):
        fig,ax=plt.subplots(figsize=(8.0,4.8));fig.subplots_adjust(left=.34,right=.96,bottom=.18,top=.84)
        for y,r in zip(positions,effects.itertuples(index=False)):
            ax.plot([r.observed_mean_distance,r.null_expected_mean_exact],[y,y],color='#CBD2D5',linewidth=2.2,zorder=1)
        ax.scatter(effects.observed_mean_distance,positions,color='#246579',s=48,zorder=3,label='Observed')
        ax.scatter(effects.null_expected_mean_exact,positions,color='white',edgecolors='#59676E',s=48,linewidths=1.3,zorder=3,label='Shuffled')
        ax.axhline(5.2,color='#D0D5D8',linewidth=.8);ax.set_yticks(positions,labels);ax.set_ylim(6.8,-.8)
        ax.set_xlabel('Mean consecutive-event distance in 4-D space');ax.set_title('Observed v. Shuffled Distances',loc='left',fontsize=13,pad=29)
        ax.legend(loc='lower left',bbox_to_anchor=(0,1),ncol=2,frameon=False,fontsize=9,borderaxespad=0)
        ax.tick_params(axis='y',length=0);ax.spines['left'].set_visible(False);ax.margins(x=.1)
        fig.savefig(OUT/'main/Figure2B_event_distance.png',dpi=render_dpi,facecolor='white');plt.close(fig)

    print('Rendering Figure 3',flush=True)
    selection(paths,OUT/'main/Figure3A_selection_occupancy.png')
    ev,summary3,support,manifest3=f3.load_inputs()
    limits=f3.projection_limits(ev,(0,3))
    def basin_map(ax):
        f3.draw_map(ax,ev,MAIN,(0,3),limits,'Basin-State Assignments')
        f3.add_basin_labels(ax.figure,ax,ev,MAIN,(0,3),'DejaVu Sans')
    single(OUT/'main/Figure3B_basin_projection.png',basin_map,render_dpi)
    local=ROOT/'outputs/downstream/local'
    feature=local/MAIN/'feature_primary3'
    primary=pd.read_csv(feature/'pairwise_basin_similarity.csv')
    st=pd.read_csv(feature/'feature_routing_stats.csv').iloc[0]
    similarity(primary,OUT/'main/Figure3C_similarity_matrices.png')
    def feature_routing(ax):
        x=primary.feature_profile_similarity_cosine
        y=primary.routing_profile_similarity_cosine
        if not (len(x)==st.n_pairs==45 and abs(np.corrcoef(x,y)[0,1]-st.pearson_r)<1e-12):
            raise ValueError('Figure 3D pairwise correlation differs')
        ax.scatter(x,y,s=29,c='#22689E',edgecolors='white',linewidths=.4)
        m,b=np.polyfit(x,y,1)
        xx=np.array([x.min(),x.max()])
        ax.plot(xx,m*xx+b,c='#50585E',lw=1)
        ax.set(xlabel='Feature-Profile Similarity',ylabel='Routing-Profile Cosine Similarity',
               xlim=(0,1.02),ylim=(0,1.02),title='Feature–Routing Correspondence')
        ax.text(.045,.055,f'$r$ = {st.pearson_r:.3f}, $p$ = {st.pearson_permutation_p_two_sided:.3f}\n{int(st.n_pairs)} basin pairs',transform=ax.transAxes)
        ax.spines[['top','right']].set_visible(False)
    single(OUT/'main/Figure3D_feature_routing.png',feature_routing,render_dpi,size=(5.2,5.1))
    print('Rendering Figure 4',flush=True)
    data4,manifest4,checked=f4.validate_and_load()
    d=data4[MAIN]
    with plt.rc_context():
        planar=f4.draw_empirical_2d(d,OUT/'main/Figure4A_empirical_2D.png',450)
        spatial=f4.draw_empirical_3d(d,'Dim1',OUT/'main/Figure4B_empirical_3D.png',450)
        extract=lambda rows:sorted((x['source'],x.get('target',x.get('destination')),x['count']) for x in rows)
        if extract(planar)!=extract(spatial) or len(planar)!=80:
            raise ValueError('2-D and 3-D empirical connections differ')
        pd.DataFrame(planar).to_csv(OUT/'plot_data/Figure4AB_empirical.csv',index=False)
        f4.draw_context_similarity(d,OUT/'main/Figure4C_context_similarity.png',450)
        conditioned=[]
        for code,ctx in [('D','social'),('E','physical')]:
            conditioned+=f4.draw_network(d,ctx,OUT/f'main/Figure4{code}_{ctx}_routing.png',450,None,'Context: '+ctx.title())
        pd.DataFrame(conditioned).to_csv(OUT/'plot_data/Figure4DE_conditioned.csv',index=False)
    print('Rendering Figure 5',flush=True)
    f5.build(ROOT/'outputs',OUT)
    supplementary_table(local)
    r=supplementary.Renderer(paths,OUT/'supplementary',450,'DejaVu Sans')
    r.run()
    shutil.copyfile(ROOT/'documentation/Supplementary_Figure_Legends.md',OUT/'supplementary/LEGENDS.md')
    finalize(r)

if __name__=='__main__':
    main()
