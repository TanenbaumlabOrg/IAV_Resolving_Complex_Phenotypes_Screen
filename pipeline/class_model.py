from __future__ import annotations
from pathlib import Path
import re, shutil, html, subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Circle, Rectangle
from matplotlib.colors import LinearSegmentedColormap
from scipy.cluster.hierarchy import linkage, leaves_list, optimal_leaf_ordering
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
from sklearn.preprocessing import RobustScaler, normalize

plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['font.family'] = ['Arial', 'DejaVu Sans']

ROOT=Path(r'.')
BASE=ROOT/'artifacts'/'figure_5'/'class_analysis'
FIG=BASE/'figures'/'.'; CODE=BASE/'pipeline'/'.'; METH=BASE/'tables'/'.'; TPL=BASE/'Template'
for d in [FIG,CODE,METH,TPL]: d.mkdir(parents=True, exist_ok=True)
SUCCESS=ROOT/'intermediate/kinetic_classes'/'Kinetic_Only'/'kinetic_only_k7_success_cells_with_routes.csv'
PROB=ROOT/'artifacts'/'figure_5'/'.'/'tables'/'.'/'export_confidence'/'successful_route_cells_export_model_features_probabilities.csv'
TEMPLATE=Path(r'C:\Screen_Paper_JS_BAK\20260923_FigureOutline-07.svg')
TEMPLATE_PNG=Path(r'C:\Screen_Paper_JS_BAK\20260923_FigureOutline-07.png')
CHROME=Path(r'C:\Program Files\Google\Chrome\Application\chrome.exe')
INK='#111827'; MUTED='#4b5563'; PALE='#cbd5e1'
OLD={'early_slow_rep_fast_export':1,'early_compact_regular':2,'fast_rep_regular_export':3,'late_fastish_progression':4,'early_regular_slower_export':5,'mid_late_slow_rep':6,'slow_export':7}
OLD_INV={v:k for k,v in OLD.items()}
ROUTES=['early_compact_regular','fast_rep_regular_export','late_fastish_progression','early_regular_slower_export','mid_late_slow_rep','slow_export']
RNUM={r:i for i,r in enumerate(ROUTES,1)}
RNAME={'early_compact_regular':'Early compact','fast_rep_regular_export':'Fast rep','late_fastish_progression':'Late fast-ish','early_regular_slower_export':'Early slow export','mid_late_slow_rep':'Mid/late slow rep','slow_export':'Slow export'}
RCOL={'early_compact_regular':'#3b6ea8','fast_rep_regular_export':'#5aa469','late_fastish_progression':'#c85a54','early_regular_slower_export':'#60a5b8','mid_late_slow_rep':'#b56576','slow_export':'#7b5ea7'}
STAGE={'early_compact_regular':('early_entry','regular_rep','compact_export'),'fast_rep_regular_export':('early_entry','fast_rep','fastrep_regular_export'),'late_fastish_progression':('delayed_entry','late_regular_rep','late_regular_export'),'early_regular_slower_export':('early_entry','regular_rep','regular_export'),'mid_late_slow_rep':('delayed_entry','late_delayed_rep','late_delayed_regular_export'),'slow_export':('early_entry','regular_rep','slow_export_node')}
POS={'start':(.50,.955),'early_entry':(.36,.80),'delayed_entry':(.70,.80),'fast_rep':(.15,.61),'regular_rep':(.36,.61),'late_regular_rep':(.72,.61),'late_delayed_rep':(.88,.61),'fastrep_regular_export':(.16,.37),'compact_export':(.30,.37),'regular_export':(.43,.37),'slow_export_node':(.56,.37),'late_regular_export':(.76,.37),'late_delayed_regular_export':(.90,.37),'rome':(.50,.075)}
USED=sorted({n for r in ROUTES for n in STAGE[r]})
REPS={1:'MX1',2:'OAS3',3:'PRKDC',4:'CANX',5:'AURKB',6:'IPO7'}
MIN_PROFILE_CELLS=14

def export_chrome(svg, w=2200, h=1600):
    svg=Path(svg)
    if not CHROME.exists(): return
    try: uri=svg.as_uri()
    except Exception: uri='file:'+svg.as_posix()
    subprocess.run([str(CHROME),'--headless','--disable-gpu','--no-sandbox',f'--window-size={w},{h}',f'--screenshot={svg.with_suffix(".png")}',uri], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    subprocess.run([str(CHROME),'--headless','--disable-gpu','--no-sandbox','--print-to-pdf-no-header',f'--print-to-pdf={svg.with_suffix(".pdf")}',uri], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)

def savefig(fig, stem, w=2200, h=1600):
    svg=FIG/f'{stem}.svg'; png=FIG/f'{stem}.png'; pdf=FIG/f'{stem}.pdf'
    fig.savefig(svg, bbox_inches='tight', pad_inches=0.02)
    fig.savefig(png, dpi=300, bbox_inches='tight', pad_inches=0.02)
    fig.savefig(pdf, bbox_inches='tight', pad_inches=0.02)
    (FIG/f'{stem}_illustrator_ungrouped.svg').write_text(svg.read_text(encoding='utf-8'), encoding='utf-8')
    plt.close(fig)
    return svg

def curate():
    c=pd.read_csv(SUCCESS); p=pd.read_csv(PROB)[['unique_cell_label_all','model_export_prob']]
    c['unique_cell_label_all']=c['unique_cell_label_all'].round().astype('int64'); p['unique_cell_label_all']=p['unique_cell_label_all'].round().astype('int64')
    c['old_speed_route']=c['k7_route'].map(OLD).astype(int); c=c.merge(p,on='unique_cell_label_all',how='inner')
    feats=['inf_tp','log2_rep_delay','log2_exp_delay']; prof=['inf_tp','rep_delay_tp','exp_delay_tp','total_tp']
    c=c[c.model_export_prob.gt(.75)].copy()  # Retain cells with P(export) > 0.75; see Methods.
    c=c[c.old_speed_route.ne(1)].dropna(subset=feats+prof).copy()  # Removed by expert curation; see Methods.
    x=c[feats].to_numpy(float); x=np.clip(x,np.nanpercentile(x,1,axis=0),np.nanpercentile(x,99,axis=0)); xs=RobustScaler().fit_transform(x)
    labels=KMeans(n_clusters=6,n_init=120,random_state=20260831).fit_predict(xs); c['curated_k6_cluster']=labels
    old=[2,3,4,5,6,7]; clusters=sorted(np.unique(labels)); mat=np.zeros((len(clusters),len(old)),int)
    for i,cl in enumerate(clusters):
        for j,rt in enumerate(old): mat[i,j]=int(((c.curated_k6_cluster==cl)&(c.old_speed_route==rt)).sum())
    ri,ci=linear_sum_assignment(-mat); cmap={clusters[i]:old[j] for i,j in zip(ri,ci)}
    c['matched_old_speed_route']=c.curated_k6_cluster.map(cmap).astype(int); c['curated6_route']=c.matched_old_speed_route.map(OLD_INV)
    c['curated6_route_number']=c.curated6_route.map(RNUM).astype(int); c['curated6_route_label']=c.curated6_route.map(RNAME)
    c['condition_label_lower']=c.condition_label.astype(str).str.lower()
    c['entry_min']=(c.inf_tp.astype(float)-1)*15; c['replication_min']=c.rep_delay_tp.astype(float)*15; c['export_min']=c.exp_delay_tp.astype(float)*15
    c['completion_min']=c.entry_min+c.replication_min+c.export_min
    c.to_csv(METH/'curated6_success_cells_exportp075_oldroute1_removed.csv',index=False)
    profile=c.groupby(['curated6_route_number','curated6_route','curated6_route_label']).agg(n_cells=('curated6_route','size'),median_entry_min=('entry_min','median'),median_replication_min=('replication_min','median'),median_export_min=('export_min','median'),mean_completion_min=('completion_min','mean')).reset_index().sort_values('curated6_route_number')
    profile.to_csv(METH/'curated6_route_profiles.csv',index=False)
    pd.crosstab(c.old_speed_route,c.matched_old_speed_route).to_csv(METH/'curated6_cluster_vs_old_route_confusion.csv')
    return c

def frac_for(cells, key, is_gene=False):
    if is_gene: sub=cells[cells.condition_label.astype(str).str.upper().eq(key.upper())]
    else: sub=cells[cells.condition_label_lower.eq(key.lower())]
    counts=sub.curated6_route.value_counts().reindex(ROUTES,fill_value=0).astype(float); n=int(counts.sum())
    return counts/(n if n else 1), n

def pxy(panel, pos):
    px,py,pw,ph=panel; x,y=pos; return px+x*pw, py+(1-y)*ph

def route_mpl_path(panel, route):
    nodes=['start',*STAGE[route],'rome']; pts=[pxy(panel,POS[n]) for n in nodes]
    verts=[pts[0]]; codes=[MplPath.MOVETO]
    for p0,p1 in zip(pts[:-1],pts[1:]):
        my=(p0[1]+p1[1])/2; verts.extend([(p0[0],my),(p1[0],my),p1]); codes.extend([MplPath.CURVE4]*3)
    return MplPath(verts,codes)

def draw_road(ax, panel, fr, title='', subtitle='', route=None, scale=1.0):
    for r in sorted(ROUTES,key=lambda rr:float(fr.get(rr,0))):
        val=float(fr.get(r,0)); lw=(1.1+15*(max(val,0)**1.28))*scale
        ax.add_patch(PathPatch(route_mpl_path(panel,r), facecolor='none', edgecolor=RCOL[r], lw=lw, capstyle='round', joinstyle='round', alpha=.88 if val>0 else .18))
    for n in USED:
        x,y=pxy(panel,POS[n]); ax.add_patch(Circle((x,y),.018*panel[2],fc='white',ec='#6b7280',lw=.9*scale,zorder=8))
    for n in ['start','rome']:
        x,y=pxy(panel,POS[n]); ax.add_patch(Circle((x,y),.045*panel[2],fc=INK,ec='white',lw=1.1*scale,zorder=9))
    ax.text(panel[0]+panel[2]/2,panel[1]-.03*panel[3],title,ha='center',va='bottom',fontsize=8)
    if route: ax.text(panel[0]+panel[2]/2,panel[1]+.02*panel[3],f'Route {RNUM[route]}: {RNAME[route]}',ha='center',va='bottom',fontsize=5.2,color=MUTED)
    if subtitle: ax.text(panel[0]+panel[2]/2,panel[1]+panel[3]+.045*panel[3],subtitle,ha='center',va='top',fontsize=4.7,color=MUTED)

def panel_a_bottom():
    fig,ax=plt.subplots(figsize=(2.0,1.55)); ax.set_xlim(0,1); ax.set_ylim(1,0); ax.axis('off')
    fr=pd.Series({r:1/len(ROUTES) for r in ROUTES}); draw_road(ax,(.05,.05,.9,.9),fr,scale=.65)
    return savefig(fig,'Figure5A_bottom_archetype_map_curated6',700,520)

def panel_b(cells):
    rows=[]
    nt=cells[cells.condition_label_lower.eq('nt')]
    rows.append({'key':'nt','label':'NT\naverage','type':'control','entry':nt.entry_min.mean(),'rep':nt.replication_min.mean(),'exp':nt.export_min.mean(),'comp':nt.completion_min.mean()})
    for r in ROUTES:
        s=cells[cells.curated6_route.eq(r)]
        rows.append({'key':r,'label':f'{RNUM[r]}\n{RNAME[r]}','type':'route','entry':s.entry_min.median(),'rep':s.replication_min.median(),'exp':s.export_min.median(),'comp':s.completion_min.mean()})
    df=pd.DataFrame(rows); fastest=df[df.type.eq('route')].comp.min(); df['delta']=df.comp-fastest
    df.to_csv(METH/'Figure5B_curated6_route_delay_heatmap_values.csv',index=False)
    colors={'entry':'#3b6ea8','rep':'#d99a2b','exp':'#5aa469'}; labels={'entry':'entry\ndelay','rep':'replication\ndelay','exp':'export\ndelay'}
    fig=plt.figure(figsize=(5.35,4.05)); gs=fig.add_gridspec(1,5,width_ratios=[1.55,1,1,1,1.55],wspace=.35,left=.02,right=.98,top=.80,bottom=.27)
    fig.suptitle('Kinetic route archetypes',fontsize=9,y=.98)
    fig.text(.5,.91,'Color scales are per timing step; numbers are measured minutes.',ha='center',fontsize=5.8,color=MUTED)
    axl=fig.add_subplot(gs[0,0]); axl.set_xlim(0,1); axl.set_ylim(len(df)-.5,-.5); axl.axis('off')
    for i,row in df.iterrows():
        col='#9ca3af' if row.type=='control' else RCOL[row.key]
        axl.add_patch(Rectangle((.79,i-.3),.045,.6,fc=col,ec='none'))
        axl.text(.73,i,row.label,ha='right',va='center',fontsize=5.8,fontweight='bold',color=col if row.type=='route' else '#374151')
    axl.axhline(.5,xmin=.35,xmax=.95,color=PALE,lw=.6)
    cbar_specs=[]
    for j,col in enumerate(['entry','rep','exp'],start=1):
        ax=fig.add_subplot(gs[0,j]); vals=df[col].astype(float); vmin,vmax=vals.min(),vals.max(); cmap=LinearSegmentedColormap.from_list(col,['#ffffff',colors[col]])
        ax.imshow(vals.to_numpy()[:,None],cmap=cmap,vmin=vmin,vmax=vmax,aspect='auto')
        cbar_specs.append((ax,cmap,vmin,vmax))
        for i,v in enumerate(vals): ax.text(0,i,f'{v:.0f}',ha='center',va='center',fontsize=5.7,fontweight='bold',color='white' if (v-vmin)/(vmax-vmin+1e-9)>.72 else INK)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(labels[col],fontsize=6.2,pad=5)
        for sp in ax.spines.values(): sp.set_color(INK); sp.set_linewidth(.6)
        ax.axhline(.5,color=PALE,lw=.6)
    for ax,cmap,vmin,vmax in cbar_specs:
        pos=ax.get_position(); cax=fig.add_axes([pos.x0+.04*pos.width,.145,pos.width*.92,.018])
        sm=plt.cm.ScalarMappable(cmap=cmap,norm=plt.Normalize(vmin=vmin,vmax=vmax)); sm.set_array([])
        cb=fig.colorbar(sm,cax=cax,orientation='horizontal')
        cb.set_ticks([vmin,vmax]); cb.set_ticklabels([f'{vmin:.0f}',f'{vmax:.0f}'])
        cb.ax.tick_params(labelsize=4.4,length=1.5,pad=1,color=INK,labelcolor=INK)
        cb.outline.set_linewidth(.35); cb.outline.set_edgecolor(INK)
    fig.text(.55,.09,'color scale: minutes within each timing step',ha='center',fontsize=4.8,color=MUTED)
    ax=fig.add_subplot(gs[0,4]); ax.set_ylim(len(df)-.5,-.5); ax.spines[['top','right','left']].set_visible(False); ax.set_yticks([])
    maxd=max(400,df.delta.max()*1.08); ax.set_xlim(0,maxd); ntx=float(df.loc[df.type.eq('control'),'delta'].iloc[0]); ax.axvline(ntx,color='#6b7280',ls=(0,(3,3)),lw=.7); ax.text(ntx,-.75,'NT mean',ha='center',fontsize=5.3,color=MUTED)
    for i,row in df.iterrows(): ax.hlines(i,0,row.delta,color=PALE,lw=1); ax.plot(row.delta,i,'o',ms=4,color='#303846' if row.type=='control' else RCOL[row.key],mec='white',mew=.4)
    ax.set_xlabel('infection duration added\nby route choice (min)',fontsize=5.4); ax.tick_params(axis='x',labelsize=5)
    return savefig(fig,'Figure5B_curated6_route_delay_heatmap',1600,1000)

def panel_d(cells):
    fig,axs=plt.subplots(2,5,figsize=(7.15,2.78)); [a.axis('off') for a in axs.ravel()]
    layout=[('nt','NT',False,0,0,None),('MX1','MX1',True,0,1,ROUTES[0]),('OAS3','OAS3',True,0,2,ROUTES[1]),('PRKDC','PRKDC',True,0,3,ROUTES[2]),('CANX','CANX',True,0,4,ROUTES[3]),('np','NP',False,1,0,None),('AURKB','AURKB',True,1,1,ROUTES[4]),('IPO7','IPO7',True,1,2,ROUTES[5])]
    summaries=[]
    for key,title,is_gene,r,c,route in layout:
        fr,n=frac_for(cells,key,is_gene); ax=axs[r,c]; ax.set_xlim(0,1); ax.set_ylim(1,0); ax.axis('off')
        dom=max(ROUTES,key=lambda rr:float(fr.get(rr,0))); subtitle=(f'n={n} cells | dom: R{RNUM[dom]} ({float(fr[dom]):.0%})' if not is_gene else f'route use {float(fr[route]):.0%}; n={n} cells')
        draw_road(ax,(.06,.12,.88,.74),fr,title,subtitle,route,scale=.34)
        if is_gene: summaries.append({'route_number':RNUM[route],'route':route,'route_name':RNAME[route],'representative_gene':title,'route_fraction':float(fr[route]),'n_success_cells':n,'forced_in_figure':title=='OAS3'})
    ax=axs[1,3]; ax.set_xlim(0,1); ax.set_ylim(1,0); ax.axis('off'); ax.text(.0,.08,'Trajectory archetype',fontsize=7.2,fontweight='bold')
    y=.22
    for rt in ROUTES:
        ax.plot([.02,.22],[y,y],color=RCOL[rt],lw=3,solid_capstyle='round'); ax.text(.30,y,f'{RNUM[rt]}  {RNAME[rt]}',va='center',fontsize=5.9); y+=.115
    axs[1,4].axis('off')
    pd.DataFrame(summaries).to_csv(METH/'Figure5D_curated6_representative_gene_summary.csv',index=False)
    fig.subplots_adjust(left=.015,right=.995,top=.94,bottom=.06,wspace=.18,hspace=.38)
    return savefig(fig,'Figure5D_curated6_combined_nt_np_and_representative_gene_roadmaps',2200,900)

def gene_profiles(cells):
    controls=cells[cells.condition_label_lower.isin(['nt','wt'])]
    glob=controls.curated6_route.value_counts(normalize=True).reindex(ROUTES,fill_value=0)
    plate={p:s.curated6_route.value_counts(normalize=True).reindex(ROUTES,fill_value=0) for p,s in controls.groupby('unique_plate_index')}
    exclude={'nt','np','wt','3xwt','bafa','bafa+np','bafa+nt'}; rows=[]
    for gl,s in cells.groupby('condition_label_lower'):
        if gl in exclude or len(s)<MIN_PROFILE_CELLS: continue
        obs=s.curated6_route.value_counts().reindex(ROUTES,fill_value=0).astype(float); exp=pd.Series(0.0,index=ROUTES)
        for p,sp in s.groupby('unique_plate_index'): exp += plate.get(p,glob)*len(sp)
        obsf=obs/obs.sum(); expf=exp/max(exp.sum(),1)
        row={'gene_lower':gl,'gene':str(s.condition_label.iloc[0]).upper(),'n_success_cells':int(obs.sum()),'mean_completion_min':float(s.completion_min.mean())}
        for i,r in enumerate(ROUTES,1): row[f'shift_r{i}']=float(obsf[r]-expf[r])
        rows.append(row)
    prof=pd.DataFrame(rows).set_index('gene_lower'); cols=[f'shift_r{i}' for i in range(1,7)]
    x=prof[cols].to_numpy(float); good=np.linalg.norm(x,axis=1)>1e-9; prof=prof.loc[good]; x=normalize(prof[cols].to_numpy(float))
    sim=pd.DataFrame(x@x.T,index=prof.index,columns=prof.index)
    # Build a fine-grained hierarchical leaf order from cosine distance.
    dist=np.sqrt(np.maximum(0.0,2.0*(1.0-sim.to_numpy(float))))
    np.fill_diagonal(dist,0.0)
    if len(prof)>1:
        condensed=squareform(dist,checks=False)
        tree=linkage(condensed,method='average')
        tree=optimal_leaf_ordering(tree,condensed)
        order=prof.index[leaves_list(tree)].tolist()
    else:
        order=prof.index.tolist()
    prof=prof.loc[order].copy(); prof['hierarchical_order']=np.arange(1,len(prof)+1)
    sim=sim.loc[order,order]
    prof.to_csv(METH/'Figure5F_curated6_gene_route_shift_profiles_hierarchical_order.csv',index_label='gene_lower')
    sim.to_csv(METH/'Figure5F_curated6_gene_route_shift_cosine_similarity_ordered.csv')
    return prof,sim,order

def panel_f(cells):
    prof,sim,order=gene_profiles(cells); n=len(order)
    cell=.105; fig_w=7.35; fig_h=max(4.6,n*cell+1.35); fig=plt.figure(figsize=(fig_w,fig_h));
    gs=fig.add_gridspec(1,3,width_ratios=[n*cell,1.55,0.34],left=.05,right=.98,top=.91,bottom=.14,wspace=.07)
    ax=fig.add_subplot(gs[0,0]); vals=sim.to_numpy(float); cmap=plt.get_cmap('PiYG_r')
    ax.imshow(vals,cmap=cmap,vmin=-1,vmax=1,interpolation='nearest')
    ax.set_xticks(range(n)); ax.set_yticks(range(n)); genes=prof.loc[order,'gene'].astype(str).tolist()
    ax.set_xticklabels(genes,rotation=90,fontsize=3.5); ax.set_yticklabels(genes,fontsize=3.5); ax.tick_params(length=0,pad=1)
    for i in range(n+1): ax.axhline(i-.5,color='black',lw=.075,alpha=.35); ax.axvline(i-.5,color='black',lw=.075,alpha=.35)
    axl=fig.add_subplot(gs[0,1],sharey=ax); axl.set_ylim(n-.5,-.5); axl.set_yticks([]); axl.spines[['top','right','left']].set_visible(False)
    delta=prof.loc[order,'mean_completion_min'].astype(float); delta=delta-delta.min(); nt=cells[cells.condition_label_lower.eq('nt')]; ntd=float(nt.completion_min.mean()-prof.mean_completion_min.min())
    maxd=min(240,max(200,float(delta.max()),ntd)*1.06); axl.set_xlim(0,maxd)
    axl.axvline(ntd,color='#6b7280',ls=(0,(3,3)),lw=.7); axl.text(ntd,-1.8,'NT mean',ha='center',fontsize=5,color=MUTED)
    for i,v in enumerate(delta): axl.hlines(i,0,v,color=PALE,lw=.75); axl.plot(v,i,'o',ms=2.3,color='#303846',mec='white',mew=.25)
    axl.tick_params(axis='x',labelsize=4.8); axl.set_xlabel('Mean completion time, minutes slower than fastest',fontsize=5.1)
    cax=fig.add_subplot(gs[0,2]); cb=fig.colorbar(plt.cm.ScalarMappable(cmap=cmap,norm=plt.Normalize(-1,1)),cax=cax); cb.set_ticks([-1,-.5,0,.5,1]); cb.ax.tick_params(labelsize=5); cb.set_label('Cosine\nsimilarity',fontsize=5.8)
    fig.suptitle('Hierarchically ordered gene similarity from curated successful-route profiles',fontsize=9.4,y=.99)
    fig.text(.46,.953,f'Genes require at least {MIN_PROFILE_CELLS} successful cells; successful cells require p(export) >= 0.75.',ha='center',fontsize=5.6,color=MUTED)
    return savefig(fig,'Figure5F_curated6_route_shift_similarity_heatmap',2400,1600)

def overlay_template(svg_a,svg_b,svg_d,svg_f):
    if TEMPLATE.exists(): shutil.copy2(TEMPLATE,TPL/TEMPLATE.name)
    if TEMPLATE_PNG.exists(): shutil.copy2(TEMPLATE_PNG,TPL/TEMPLATE_PNG.name)
    base=TEMPLATE.read_text(encoding='utf-8',errors='replace')
    # This is an editable-draft overlay: individual panels are also saved separately as editable SVGs.
    def img(path,x,y,w,h):
        href=Path(path).with_suffix('.png').as_posix()
        return f'<image x="{x}" y="{y}" width="{w}" height="{h}" href="file:{href}" preserveAspectRatio="xMidYMid meet"/>'
    ov=[]
    def mask(x,y,w,h): ov.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="white"/>')
    mask(147,137,86,56); ov.append(img(svg_a,147,137,86,56))
    mask(229,55,134,154); ov.append(img(svg_b,229,53,134,156))
    mask(60,204,505,198); ov.append(img(svg_d,58,204,507,198))
    mask(184,397,373,292); ov.append(img(svg_f,184,397,373,292))
    out=FIG/'Figure5_Main_curated6_template_replaced_preview.svg'; out.write_text(base.replace('</svg>','\n'+'\n'.join(ov)+'\n</svg>'),encoding='utf-8')
    export_chrome(out,2200,3100); return out

def write_notes():
    note=f'''# Figure 5 curated six-route build notes

## Route curation
- Started from `kinetic_only_k7_success_cells_with_routes.csv`.
- Expert-curated removal: all cells assigned to original route 1 (`early_slow_rep_fast_export`) were excluded.
- Additional success-stringency filter: retained only cells with `model_export_prob >= 0.75`.
- Refit k=6 on `inf_tp`, `log2_rep_delay`, and `log2_exp_delay` after 1st/99th percentile clipping and robust scaling.
- New clusters were matched back to old routes 2-7 by maximum overlap and displayed as speed-ranked routes 1-6.
- OAS3 is manually forced as panel-D route-2 representative by user choice, even though RIN2 is numerically cleaner after curation.

## Template typography/layout audit
- Template SVG viewBox: `0 0 595.28 841.89`.
- Editable SVG text is present. Key template classes use Arial/Arial Narrow around 5-6 pt for plot text.
- Panel anchors read from SVG: A `(50.35,58.4)`, B `(216.25,58.4)`, C `(362.88,58.4)`, D `(50.35,207.17)`, E `(50.33,399.39)`, F `(177.43,399.39)`.
- C and E were intentionally left untouched in the template preview; A cartoon remains except the bottom route-archetype mini-map is replaced.

## Output caveat
- Individual panels are saved as editable SVG/PDF/PNG assets in `Figures/`.
- The full template preview uses PNG overlays to preserve the supplied Illustrator layout quickly; use the individual SVG panels for final Illustrator editing/replacement.
'''
    (METH/'FIGURE5_CURATED6_BUILD_NOTES.md').write_text(note,encoding='utf-8')

def main():
    cells=curate(); a=panel_a_bottom(); b=panel_b(cells); d=panel_d(cells); f=panel_f(cells); full=overlay_template(a,b,d,f); write_notes()
    print('Wrote curated Figure 5 assets:')
    for p in [a,b,d,f,full]: print(p)

if __name__=='__main__': main()



