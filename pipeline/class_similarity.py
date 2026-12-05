from __future__ import annotations
from pathlib import Path
import html, importlib.util, subprocess, math
import numpy as np
import pandas as pd

ROOT=Path(r'.')
BASE=ROOT/'artifacts'/'figure_5'/'class_analysis'
FIG=BASE/'figures'/'.'; METH=BASE/'tables'/'.'
BUILD=BASE/'pipeline'/'.'/'class_model.py'
spec=importlib.util.spec_from_file_location('curated_build', BUILD)
b=importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
INK=b.INK; MUTED=b.MUTED; PALE=b.PALE
ROUTES=b.ROUTES; RNUM=b.RNUM; RNAME=b.RNAME; RCOL=b.RCOL; STAGE=b.STAGE; POS=b.POS; USED=b.USED; REPS=b.REPS
CHROME=b.CHROME

def esc(v): return html.escape(str(v), quote=True)
def text(parts,x,y,v,size=24,weight='400',fill=INK,anchor='start',baseline='alphabetic',rotate=None,family='Arial, DejaVu Sans'):
    tr=f' transform="rotate({rotate:.2f} {x:.2f} {y:.2f})"' if rotate is not None else ''
    parts.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" dominant-baseline="{baseline}"{tr} font-family="{family}" font-size="{size}" font-weight="{weight}" fill="{fill}">{esc(v)}</text>')
def line(parts,x1,y1,x2,y2,stroke,sw=1,opacity=1,dash='',cap='butt'):
    d=f' stroke-dasharray="{dash}"' if dash else ''
    parts.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{stroke}" stroke-width="{sw:.3f}" opacity="{opacity}" stroke-linecap="{cap}"{d}/>')
def rect(parts,x,y,w,h,fill,stroke='none',sw=0,opacity=1):
    parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.3f}" opacity="{opacity}"/>')
def circle(parts,cx,cy,r,fill,stroke='none',sw=0,opacity=1):
    parts.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.3f}" opacity="{opacity}"/>')
def interp(c1,c2,t):
    t=max(0,min(1,float(t))); a=np.array([int(c1[i:i+2],16) for i in (1,3,5)],float); bb=np.array([int(c2[i:i+2],16) for i in (1,3,5)],float)
    return '#'+''.join(f'{int(round(x)):02x}' for x in np.clip(a+(bb-a)*t,0,255))
def piyg_r(v):
    v=max(-1,min(1,float(v))); green='#276419'; gl='#e6f5d0'; pl='#fde0ef'; pink='#8e0152'; white='#f7f7f7'
    if v < -.5: return interp(green,gl,(v+1)/.5)
    if v < 0: return interp(gl,white,(v+.5)/.5)
    if v < .5: return interp(white,pl,v/.5)
    return interp(pl,pink,(v-.5)/.5)
def pxy(panel,pos):
    px,py,pw,ph=panel; x,y=pos; return px+x*pw, py+(1-y)*ph
def route_path(panel,route):
    nodes=['start',*STAGE[route],'rome']; pts=[pxy(panel,POS[n]) for n in nodes]; d=[f'M {pts[0][0]:.2f} {pts[0][1]:.2f}']
    for p0,p1 in zip(pts[:-1],pts[1:]):
        my=(p0[1]+p1[1])/2; d.append(f'C {p0[0]:.2f} {my:.2f}, {p1[0]:.2f} {my:.2f}, {p1[0]:.2f} {p1[1]:.2f}')
    return ' '.join(d)
def save_svg(stem,parts,w,h,physical_width_pt=None):
    if physical_width_pt:
        ph=physical_width_pt*h/w; head=f'<svg xmlns="http://www.w3.org/2000/svg" width="{physical_width_pt:.3f}pt" height="{ph:.3f}pt" viewBox="0 0 {w} {h}">'
    else: head=f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
    path=FIG/f'{stem}.svg'; path.write_text('\n'.join([head,'<rect width="100%" height="100%" fill="white"/>',*parts,'</svg>']),encoding='utf-8')
    (FIG/f'{stem}_illustrator_ungrouped.svg').write_text(path.read_text(encoding='utf-8'),encoding='utf-8')
    if CHROME.exists():
        uri=path.as_uri(); subprocess.run([str(CHROME),'--headless','--disable-gpu','--no-sandbox',f'--window-size={w},{h}',f'--screenshot={path.with_suffix(".png")}',uri],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=False); subprocess.run([str(CHROME),'--headless','--disable-gpu','--no-sandbox','--print-to-pdf-no-header',f'--print-to-pdf={path.with_suffix(".pdf")}',uri],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=False)
    return path

def visual_lw(frac,width_exaggeration=1,min_lw=2.1,max_extra=33,global_multiplier=2.99):
    return global_multiplier*(min_lw+(max_extra*width_exaggeration)*(max(float(frac),0)**1.28))
def draw_route(parts,panel,route,frac,width_exaggeration=1,alpha=.88):
    parts.append(f'<path d="{route_path(panel,route)}" fill="none" stroke="{RCOL[route]}" stroke-width="{visual_lw(frac,width_exaggeration):.2f}" stroke-linecap="round" stroke-linejoin="round" opacity="{alpha}"/>')
def draw_nodes(parts,panel):
    for n in USED:
        x,y=pxy(panel,POS[n]); circle(parts,x,y,6.2,'#ffffff',stroke='#6b7280',sw=2)
    for n in ['start','rome']:
        x,y=pxy(panel,POS[n]); circle(parts,x,y,19 if n=='start' else 22,INK,stroke='#ffffff',sw=2.2)

def draw_single(parts,panel,fr,label,subtitle='',route=None,width_exaggeration=1):
    px,py,pw,ph=panel; text(parts,px+pw/2,py-56,label,size=39,anchor='middle')
    if route: text(parts,px+pw/2,py-16,f'Route {RNUM[route]}: {RNAME[route]}',size=24,fill=MUTED,anchor='middle')
    for r in sorted(ROUTES,key=lambda rr:float(fr.get(rr,0))): draw_route(parts,panel,r,float(fr.get(r,0)),width_exaggeration,alpha=.87 if float(fr.get(r,0))>0 else .18)
    draw_nodes(parts,panel)
    if subtitle: text(parts,px+pw/2,py+ph+45,subtitle,size=20,fill=MUTED,anchor='middle')

def make_d(cells):
    w,h=7300,2950; parts=[]; margin_x=165; top_y=235; panel_w,panel_h=1180,1165; normal_gap=75; control_gap=210; row_gap=250
    col=[margin_x]; col.append(col[-1]+panel_w+control_gap)
    for _ in range(3): col.append(col[-1]+panel_w+normal_gap)
    row=[top_y,top_y+panel_h+row_gap]
    summary=[]
    for cond,label,ri in [('nt','NT',0),('np','NP',1)]:
        fr,n=b.frac_for(cells,cond,False); dom=max(ROUTES,key=lambda r:float(fr.get(r,0))); sub=f'n={n} successful cells | dominant: Route {RNUM[dom]} ({float(fr[dom]):.0%})'
        draw_single(parts,(col[0],row[ri],panel_w,panel_h),fr,label,sub)
    positions={1:(col[1],row[0],panel_w,panel_h),2:(col[2],row[0],panel_w,panel_h),3:(col[3],row[0],panel_w,panel_h),4:(col[4],row[0],panel_w,panel_h),5:(col[1],row[1],panel_w,panel_h),6:(col[2],row[1],panel_w,panel_h)}
    for rn,gene in REPS.items():
        route=ROUTES[rn-1]; fr,n=b.frac_for(cells,gene,True); rf=float(fr.get(route,0)); sub=f'route use {rf:.0%}; n={n} cells'
        draw_single(parts,positions[rn],fr,gene,sub,route=route)
        summary.append({'route_number':rn,'route':route,'route_name':RNAME[route],'representative_gene':gene,'route_fraction':rf,'n_success_cells':n,'forced_in_figure':gene=='OAS3'})
    # Legend occupies lower-right two slots, mirroring old combined panel style.
    lx=col[3]+60; ly=row[1]+75
    text(parts,lx,ly,'Trajectory archetype',size=38,weight='700')
    yy=ly+105
    for rt in ROUTES:
        line(parts,lx,yy,lx+120,yy,RCOL[rt],sw=18,cap='round')
        text(parts,lx+165,yy+7,f'{RNUM[rt]}',size=32,baseline='middle')
        text(parts,lx+225,yy+7,RNAME[rt],size=27,baseline='middle')
        yy+=98
    pd.DataFrame(summary).to_csv(METH/'Figure5D_curated6_representative_gene_summary.csv',index=False)
    return save_svg('Figure5D_curated6_combined_nt_np_and_representative_gene_roadmaps',parts,w,h)

def build_profiles(cells):
    prof,sim,order=b.gene_profiles(cells)
    prof.to_csv(METH/'Figure5F_curated6_gene_route_shift_profiles_hierarchical_order.csv',index_label='gene_lower')
    sim.to_csv(METH/'Figure5F_curated6_gene_route_shift_cosine_similarity_ordered.csv')
    return prof,sim,order

def make_f(cells):
    prof,sim,order=build_profiles(cells); n=len(order)
    cell=22; matrix_x=170; matrix_y=185; msize=n*cell; lol_x=matrix_x+msize+48; lol_w=280; cb_x=lol_x+lol_w+62; cb_y=matrix_y+330; cb_w=26; cb_h=330
    w,h=2400,1600; parts=[]
    text(parts,850,62,'Hierarchically ordered gene similarity from curated successful-route shift profiles',size=34,anchor='middle')
    text(parts,850,98,f'Genes require at least {b.MIN_PROFILE_CELLS} successful cells; successful cells require p(export) >= 0.75.',size=18,fill=MUTED,anchor='middle')
    vals=sim.to_numpy(float)
    for r in range(n):
        for c in range(n): rect(parts,matrix_x+c*cell,matrix_y+r*cell,cell,cell,piyg_r(vals[r,c]),stroke='#111827',sw=.075)
    rect(parts,matrix_x,matrix_y,msize,msize,'none',stroke=INK,sw=2)
    display=prof.loc[order]
    for i,(gl,row) in enumerate(display.iterrows()):
        y=matrix_y+i*cell+cell*.72; x=matrix_x-8; text(parts,x,y,row['gene'],size=9,anchor='end',family='Arial Narrow, Arial')
        tx=matrix_x+i*cell+cell*.52; ty=matrix_y+msize+8
        parts.append(f'<text transform="translate({tx:.2f},{ty:.2f}) rotate(90)" text-anchor="start" font-family="Arial Narrow, Arial" font-size="8" fill="{INK}">{esc(row["gene"])}</text>')
    minutes=display.mean_completion_min.astype(float).to_numpy(); fastest=float(np.nanmin(minutes)); delta=np.maximum(0,minutes-fastest)
    nt=cells[cells.condition_label_lower.eq('nt')]; ntd=max(0,float(nt.completion_min.mean()-fastest)); axis_max=max(200,float(np.nanmax(delta)),ntd)*1.06; axis_max=min(240,axis_max)
    def tx(v): return lol_x+min(max(float(v),0),axis_max)/axis_max*lol_w
    ntx=tx(ntd); line(parts,ntx,matrix_y-8,ntx,matrix_y+msize,'#6b7280',sw=1.4,dash='4 6',opacity=.78); text(parts,ntx,matrix_y-18,'NT mean',size=11,fill=MUTED,anchor='middle')
    for i,d in enumerate(delta):
        y=matrix_y+i*cell+cell/2; end=tx(d); line(parts,lol_x,y,end,y,PALE,sw=2.2,cap='round'); circle(parts,end,y,4.2,'#303846',stroke='white',sw=.8)
    ay=matrix_y+msize+50; line(parts,lol_x,ay,lol_x+lol_w,ay,'#9aa4b2',sw=1.2)
    ticks=[0,50,100,150,200]
    if axis_max>220: ticks.append(240)
    for tick in ticks:
        if tick <= axis_max+1e-9:
            x=tx(tick); line(parts,x,ay-5,x,ay+5,'#9aa4b2',sw=1); text(parts,x,ay+23,f'{tick:g}',size=10,fill=MUTED,anchor='middle')
    line(parts,ntx,ay-13,ntx,ay+13,'#6b7280',sw=1.2,dash='3 4'); text(parts,ntx,ay+41,f'NT +{ntd:.0f}',size=9.5,fill=MUTED,anchor='middle')
    text(parts,lol_x+lol_w/2,ay+68,'Mean completion time, minutes slower than fastest',size=13,anchor='middle')
    for j in range(160):
        val=-1+2*j/159; y=cb_y+cb_h-(j+1)*cb_h/160; rect(parts,cb_x,y,cb_w,cb_h/160+.6,piyg_r(val))
    rect(parts,cb_x,cb_y,cb_w,cb_h,'none',stroke=INK,sw=1.5)
    for tick in [-1,-.5,0,.5,1]:
        y=cb_y+cb_h-((tick+1)/2)*cb_h; line(parts,cb_x+cb_w,y,cb_x+cb_w+8,y,INK,sw=1); text(parts,cb_x+cb_w+14,y+4,f'{tick:g}',size=13)
    text(parts,cb_x+cb_w/2,cb_y-18,'Cosine',size=14,anchor='middle'); text(parts,cb_x+cb_w/2,cb_y-2,'similarity',size=14,anchor='middle')
    return save_svg('Figure5F_curated6_route_shift_similarity_heatmap',parts,w,h)

def main():
    cells=b.curate(); print(make_d(cells)); print(make_f(cells))
if __name__=='__main__': main()


