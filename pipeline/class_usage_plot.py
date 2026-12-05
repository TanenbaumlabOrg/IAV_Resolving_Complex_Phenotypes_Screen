from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.patches import Rectangle

BASE=Path(r'.\artifacts\figure_5')
DATA=BASE/'tables/supplementary'
OUT=BASE/'figures/supplementary'
OUT.mkdir(parents=True, exist_ok=True)
counts=pd.read_csv(DATA/'Figure5S_route_cell_count_support.csv',index_col='condition')
cols=[str(i) for i in range(1,7)]
relative=counts[cols].div(counts[cols].max(axis=1).replace(0,np.nan),axis=0)
relative.assign(total=counts.total).to_csv(DATA/'class_usage_plot_rowmax_values.csv')
controls=['NT','WT','3XWT','NP']
genes=sorted(set(counts.index)-set(controls))
blocks=np.array_split(np.array(genes),4)
maxrows=max(map(len,blocks))
plt.rcParams.update({'font.family':'Arial','font.size':8,'svg.fonttype':'none','pdf.fonttype':42})
colors=plt.get_cmap('Blues')(np.linspace(0,1,256)); colors[0]=[1,1,1,1]
cmap=ListedColormap(colors); cmap.set_bad('#e4e7ea')
route_colors=['#3b6ea8','#5aa469','#c85a54','#60a5b8','#b56576','#7b5ea7']
fig=plt.figure(figsize=(11.8,8.2),facecolor='white')
fig.text(.5,.975,'Route usage and successful-cell support',ha='center',va='top',fontsize=15)
fig.text(.5,.94,'Within each gene, the most-used route sets the color maximum; n = total successful cells.',ha='center',fontsize=9,color='#596875')

def matrix(ax,keys,reference=False):
    vals=relative.loc[keys,cols].to_numpy()
    ax.imshow(vals,cmap=cmap,vmin=0,vmax=1,interpolation='nearest',aspect='auto')
    ax.set_xlim(-.5,5.5)
    ax.set_ylim((.5 if reference else maxrows-.5),-.5)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([('3xWT' if k=='3XWT' else k) for k in keys],fontsize=9 if reference else 8)
    ax.set_xticks(range(6)); ax.set_xticklabels(range(1,7),fontsize=8)
    ax.xaxis.tick_top(); ax.tick_params(length=0,pad=4)
    for tick,col in zip(ax.get_xticklabels(),route_colors): tick.set_color(col); tick.set_fontweight('bold')
    for sp in ax.spines.values(): sp.set_visible(False)
    for y,key in enumerate(keys):
        total=int(counts.loc[key,'total'])
        if total==0:
            ax.add_patch(Rectangle((-.5,y-.5),6,1,fc='#e4e7ea',ec='#a9b0b7',hatch='////',lw=0))
        ax.text(6.6,y,f'{total:,}',va='center',ha='right',fontsize=9 if reference else 8,color='#263440',clip_on=False)
    ax.text(6.6,-1.05,'n',ha='right',va='center',fontsize=8,fontstyle='italic',clip_on=False)
    for y in np.arange(-.5,len(keys),1): ax.hlines(y,-.5,5.5,color='white',lw=.7)
    for x in np.arange(-.5,6,1): ax.vlines(x,-.5,len(keys)-.5,color='white',lw=.7)

for i,(control,block) in enumerate(zip(controls,blocks)):
    x=.09+i*.245
    ref=fig.add_axes([x,.853,.118,.027])
    matrix(ref,[control],True)
    ax=fig.add_axes([x,.125,.118,.652])
    matrix(ax,list(block))
    fig.text(x+.059,.812,f'{block[0]} - {block[-1]}',ha='center',fontsize=8.5,color='#596875')
fig.add_artist(plt.Line2D([.025,.98],[.836,.836],transform=fig.transFigure,color='#cbd2d8',lw=.8))
fig.text(.026,.071,'White = no cells in that route. Hatched row = no retained successful cells.\nGenes are alphabetical, top to bottom within each block.',ha='left',va='top',fontsize=8,color='#596875',linespacing=1.6)
cax=fig.add_axes([.70,.051,.25,.015])
cb=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,1),cmap=cmap),cax=cax,orientation='horizontal')
cb.set_ticks([0,.25,.5,.75,1]); cb.set_ticklabels(['0','0.25','0.5','0.75','1'])
cb.ax.tick_params(labelsize=8,length=2,pad=3); cb.outline.set_linewidth(.5)
cb.ax.set_title('Route count / largest route count in that row',fontsize=8,pad=7)
stem='class_usage_plot_rowmax'
for ext in ['png','svg','pdf']: fig.savefig(OUT/f'{stem}.{ext}',dpi=300,facecolor='white')
if '--preview' in sys.argv:
    fig.savefig(Path(__file__).parent/f'{stem}_preview.png',dpi=140,facecolor='white')
plt.close(fig)
print(OUT/f'{stem}.png')
