"""Deliberately selected illustrative replication examples, not performance estimates."""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['svg.fonttype']='none'
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BUNDLE = Path(__file__).resolve().parents[2]
MAIN_CODE = BUNDLE/'pipeline'/'.'
if str(MAIN_CODE) not in sys.path:
    sys.path.insert(0, str(MAIN_CODE))

from data_io import read_table
from make_timing_prediction_scatter_90pct import clean_svg_for_illustrator

SOURCE=MAIN_CODE/'validation'/'models_historical'
OUT=BUNDLE/'figures'/'supplementary'
COLORS=['#287c76','#be6b37','#5368a0']


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cv=pd.read_csv(SOURCE/'replication_cv_predictions.csv')
    timing=pd.read_csv(SOURCE/'replication_timing_predictions.csv').set_index('unique_identifier')
    model_bundle=joblib.load(SOURCE/'mdl_rf_replication_spotcount_7feature_psi.joblib')
    manifest=model_bundle['input_manifest']
    hdf=Path(manifest['source'])
    ids=read_table(hdf,'meta_data',['unique_identifier']).iloc[:,0].to_numpy()
    mask=np.isin(ids,cv['unique_identifier'])
    times=read_table(hdf,'time_index').iloc[:,0].to_numpy()[mask]
    spots=read_table(hdf,'feature_data',[manifest['columns']['spots']]).iloc[:,0].to_numpy()[mask]
    data=pd.DataFrame({'unique_identifier':ids[mask],'tp':times,'spots':spots})
    tracks={tid:g.sort_values('tp').copy() for tid,g in data.groupby('unique_identifier')}
    candidates=[]
    for row in cv.itertuples():
        if row.label!=row.base_prediction:continue
        # Negative examples must also remain negative after optional correction.
        if row.label==0 and row.posthoc_rescue_prediction_apparent!=0:continue
        track=tracks[row.unique_identifier]
        if track['tp'].min()!=1 or track['tp'].max()<60:continue
        x=track['spots'].to_numpy(float)
        early=track[(track['tp']>=3)&(track['tp']<=8)]['spots']
        info={'unique_identifier':row.unique_identifier,'condition_index':row.condition_index,'label':row.label,
              'base_probability':row.base_probability,'early_median':float(early.median()),'max_spots':float(x.max()),
              'roughness':float(np.mean(np.abs(np.diff(x)))/max(1,np.mean(x)))}
        if row.label==1:
            if row.unique_identifier not in timing.index:continue
            t=timing.loc[row.unique_identifier]
            annotation=float(t['annotated_time_point']);prediction=float(t['predicted_time_point'])
            error=prediction-annotation
            if abs(error) not in [0,1]:continue
            pre=track[(track['tp']>=annotation-5)&(track['tp']<annotation)]['spots']
            post=track[(track['tp']>=annotation)&(track['tp']<=annotation+10)]['spots']
            if len(pre)!=5 or len(post)!=11 or pre.median()<=0:continue
            if prediction not in track['tp'].values:continue
            info.update({'annotated_tp':annotation,'predicted_tp':prediction,'error_tp':error,
                         'pre_replication_median':float(pre.median()),'local_peak':float(post.max())})
        candidates.append(info)
    candidates=pd.DataFrame(candidates)
    pos=candidates[candidates['label']==1]
    chosen=[]
    # Cover load levels; reserve the middle regime for a one-frame timing error.
    for target,error in [(4,0),(10,1),(20,0)]:
        pool=pos[(pos['error_tp'].abs()==error)&(~pos['unique_identifier'].isin([r['unique_identifier'] for r in chosen]))].copy()
        pool['selection_score']=3*np.abs(np.log(pool['pre_replication_median']/target))+.3*pool['roughness']
        row=pool.sort_values(['selection_score','unique_identifier']).iloc[0].to_dict()
        row['target_pre_spots']=target;chosen.append(row)
    neg=candidates[(candidates['label']==0)&(candidates['early_median']>0)]
    for target in [4,10,20]:
        pool=neg[~neg['unique_identifier'].isin([r['unique_identifier'] for r in chosen])].copy()
        pool['selection_score']=3*np.abs(np.log(pool['early_median']/target))+.3*pool['roughness']
        row=pool.sort_values(['selection_score','unique_identifier']).iloc[0].to_dict()
        row['target_pre_spots']=target;chosen.append(row)
    # User-approved examples. Negative replacements preserve the original spot
    # regimes while avoiding sustained declines across the observed track.
    approved_ids = [34400, 34579, 34257, 3878, 3547, 4018]
    selected=candidates.set_index('unique_identifier').loc[approved_ids].reset_index()
    selected['target_pre_spots']=[4,10,20,4,10,20]
    assert sorted(selected[selected['label']==1]['error_tp'].abs().tolist())==[0,0,1]
    selected.to_csv(OUT/'representative_replication_traces_selected_cells.csv',index=False)
    candidates.to_csv(OUT/'representative_replication_traces_candidate_selection_metrics.csv',index=False)
    pd.concat([tracks[tid] for tid in selected['unique_identifier']]).to_csv(OUT/'representative_replication_traces_selected_full_traces.csv',index=False)
    for median in [False,True]:
        draw(selected,tracks,median)
    (OUT/'representative_replication_legend.txt').write_text(
        'Illustrative replication examples selected from saved base-model out-of-fold predictions. All positives are base true positives, not rescued calls. '
        'Two positive examples have exact timing agreement and one differs by one acquired frame (15 min), using saved unadjusted cross-validated timing predictions rounded to acquired frames. '
        'Positive selection targets median spot counts near 4, 10 and 20 over the five acquired frames immediately before annotated replication, with relative roughness as a secondary criterion. '
        'The middle target is reserved for the one-frame timing error. Cell 34579 replaces 34251 after visual review to illustrate a clear rise near onset. This deliberately favorable illustrative selection is not a performance estimate. '
        'Negative examples are base true negatives that remain negative after correction; they span early median spot levels (TP3-8). Cells 3878 and 4018 replace declining traces with examples from the same low- and high-count regimes that have stable early-to-late spot levels. Negative examples need not be infection-negative. '
        'All selected tracks begin at TP1 and extend to at least TP60. Full observed traces are displayed without extrapolation; trace endpoints can differ. '
        'Raw spot counts are solid; the optional dotted line is a centered three-frame moving median using available samples at endpoints, for display only. '
        'Open circles mark manual replication onset and filled dots mark predicted onset on the raw trace, without annotation-assisted shifts. '
        'Coincident markers form a dot within a circle. Time in minutes is (TP-1)*15. A shared y-axis is used for positive and negative panels.\n',encoding='utf-8')
    print(selected.to_string(index=False))


def panel(ax,selected,tracks,positive,median,ymax,xmax):
    for color,(_,cell) in zip(COLORS,selected[selected['label']==int(positive)].iterrows()):
        track=tracks[cell['unique_identifier']]
        x=(track['tp']-1)*15;y=track['spots']
        level=cell['pre_replication_median'] if positive else cell['early_median']
        label=f"Cell {int(cell['unique_identifier'])} ({level:g} {'pre-onset' if positive else 'early'} spots)"
        ax.plot(x,y,color=color,lw=1.5,label=label,zorder=2)
        if median:ax.plot(x,y.rolling(3,center=True,min_periods=1).median(),color=color,lw=2.1,ls=':',zorder=4)
        if positive:
            for field,size,filled in [('annotated_tp',105,False),('predicted_tp',24,True)]:
                tp=cell[field];value=track.loc[track['tp']==tp,'spots'].iloc[0]
                ax.scatter([(tp-1)*15],[value],s=size,facecolors=color if filled else 'none',edgecolors=color,lw=1.6,zorder=7)
    ax.set_title('True positives (no rescue)' if positive else 'True negatives',fontsize=12)
    ax.set(xlim=(0,xmax),ylim=(-1,ymax),xlabel='Time (min)',ylabel='Spot count per nucleus')
    ax.set_xticks(np.arange(0,xmax+1,240));ax.grid(color='.91',lw=.6);ax.set_axisbelow(True)
    ax.legend(frameon=False,fontsize=7.5,loc='upper right')
    for side in ['top','right']:ax.spines[side].set_visible(False)


def legend(fig,median):
    handles=[Line2D([],[],color='.2',lw=1.5,label='Raw counts')]
    if median:handles.append(Line2D([],[],color='.2',ls=':',lw=2.1,label='3-frame moving median'))
    handles += [Line2D([],[],color='.2',marker='o',mfc='none',markersize=9,ls='none',label='Annotated onset'),Line2D([],[],color='.2',marker='o',markersize=4,ls='none',label='Predicted onset')]
    fig.legend(handles=handles,loc='outside lower center',ncol=2,frameon=False,fontsize=9)


def save(fig,stem):
    raw=OUT/f'{stem}_raw.svg';fig.savefig(raw,bbox_inches='tight');fig.savefig(OUT/f'{stem}.png',dpi=600,bbox_inches='tight')
    clean_svg_for_illustrator(raw,OUT/f'{stem}.svg',OUT/f'{stem}.ai');plt.close(fig)


def draw(selected,tracks,median):
    xmax=max(float(tracks[tid]['tp'].max()-1)*15 for tid in selected['unique_identifier'])
    ymax=float(selected['max_spots'].max())*1.3+1
    suffix='median3' if median else 'raw'
    fig,axes=plt.subplots(1,2,figsize=(10,4.8),constrained_layout=True)
    for ax,positive in zip(axes,[True,False]):panel(ax,selected,tracks,positive,median,ymax,xmax)
    fig.suptitle('Replication | Selected representative spot-count traces',fontsize=14);legend(fig,median)
    save(fig,f'replication_overlaid_{suffix}_traces')
    for positive in [True,False]:
        fig,ax=plt.subplots(figsize=(5.3,4.6),constrained_layout=True)
        panel(ax,selected,tracks,positive,median,ymax,xmax);legend(fig,median)
        save(fig,f"replication_overlaid_{suffix}_{'positive' if positive else 'negative'}")


if __name__=='__main__':main()
