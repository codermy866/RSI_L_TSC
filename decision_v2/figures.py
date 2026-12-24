from .common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.titlelocation':'left','axes.titleweight':'bold','axes.grid':False})
def read(k):return pd.read_csv(out/(k+'.csv'))
def save(fig,name,title,foot):
    fig.suptitle(title,x=.035,y=.98,ha='left',fontsize=15,fontweight='bold',color='#17354a')
    fig.text(.035,.018,foot,fontsize=9,color='#465962')
    fig.tight_layout(rect=(.02,.055,.99,.94))
    for ext in ['pdf','png']:fig.savefig(out/'figures'/(name+'.'+ext),dpi=300)
    plt.close(fig)
palette=['#176581','#d95e31','#66a694','#88549c']
sel="stage=='solver' and scenario=='original'"
d=read('utility_decomposition').query(sel+" and center=='macro'").set_index('method').sort_values('weighted')
fig,ax=plt.subplots(figsize=(9,6))
d[['weighted','cost']].rename(columns={'weighted':'Weighted log loss','cost':'Acquisition cost'}).plot.barh(stacked=True,color=palette,ax=ax)
ax.set(xlabel='Negative utility  (lower is better)',ylabel='',xlim=(0,2.05));ax.legend(loc='upper center',bbox_to_anchor=(.5,1.11),ncol=2,frameon=False)
save(fig,'01_decomposition','What drives the utility gap?','Center-equal means  /  budget 4  /  all evidence is an unrestricted reference')
d=read('calibration_by_center').query(sel+" and center=='pooled'")
fig,axes=plt.subplots(3,5,figsize=(13,8),sharex=True,sharey=True)
for ax,(m,g) in zip(axes.flat,d.groupby('method')):
    ax.plot([0,1],[0,1],ls='--',color='#94a6ad')
    ax.plot(g.pred,g.observed,color=palette[0],lw=1)
    ax.scatter(g.pred,g.observed,s=6+g.n*.13,color=palette[0]);ax.set_title(m,fontsize=10)
    ax.set(xlim=(-.04,1.04),ylim=(-.04,1.04))
axes.flat[-1].axis('off')
fig.supxlabel('Predicted probability',y=.052);fig.supylabel('Observed fraction',x=.01)
save(fig,'02_calibration','Reliability of the historical reader','935 patients pooled  /  probabilities averaged across seeds  /  point area reflects bin size')
mods=['HPV','TCT','Colposcopy','OCT']
fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True)
d=pd.read_csv(work/'scatter.csv')
for ax,k,col in zip(axes.flat,mods,palette):
    z=d[d['mod']==k]
    ax.scatter(z.ig,z.net,s=4,alpha=.16,color=col,rasterized=True)
    ax.axhline(0,color='#40494b',lw=.8,ls='--')
    ax.set_title(k)
fig.supxlabel('Predicted probability disagreement (nats)',y=.054);fig.supylabel('Observed weighted loss reduction less cost',x=.006)
save(fig,'03_disagreement','Predicted disagreement and realized net gain','Scaled model  /  up to 300 sampled actions per modality and fold  /  all candidates used for statistics')
d=read('service_rates').groupby(['method','mod']).mean(numeric_only=True)
fig,axes=plt.subplots(1,3,figsize=(12,4.8),sharey=True)
for ax,method in zip(axes,['fixed_order','wm_one','wm_two']):
    z=d.loc[method].loc[mods,['available','chosen','conditional']]
    z.plot.bar(rot=30,color=palette,ax=ax,legend=False,width=.78);ax.set_title(method);ax.set(xlabel='',ylim=(0,1.05))
axes[0].set_ylabel('Fraction of decisions')
fig.legend(axes[0].containers,['Available','Chosen','Chosen if available'],loc='upper center',bbox_to_anchor=(.5,.90),ncol=3,frameon=False)
fig.subplots_adjust(left=.07,right=.985,top=.74,bottom=.25)
fig.suptitle('Availability and selection on actual trajectories',x=.035,ha='left',fontweight='bold',fontsize=15)
fig.text(.035,.02,'Center-equal means  /  STOP included in decision counts',color='#465962')
for ext in ['pdf','png']:fig.savefig(out/'figures'/('04_frequency.'+ext),dpi=300)
plt.close(fig)
d=read('matched_streak')
fig,ax=plt.subplots(figsize=(8,5))
for i,m in enumerate(['wm_one','wm_two','wm_two_raw']):
    z=d[d.method==m]
    ax.plot([1,2,3],np.average(z[['first','second','third']],weights=z.n,axis=0),marker='o',label=f'{m}  (n={z.n.sum()})',color=palette[i])
ax.set(xticks=[1,2,3],xlabel='Consecutive colposcopy call',ylabel='Mean net gain');ax.axhline(0,ls='--',color='grey');ax.legend(frameon=False)
save(fig,'05_marginal','Marginal value within complete three-view runs','Matched trajectories only  /  n counts patient-seed runs, not unique patients')
if (out/'reader_comparison.csv').exists():
    z=read('reader_comparison')
    z=z[(z.weight==1)&(z.policy.isin(['random','fixed_order']))&(~z.center.isin(['pooled','macro']))]
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,metric in zip(axes,['logloss','auroc']):
        table=z.query("(reader=='R0' and calibration=='raw') or (reader!='R0' and calibration=='cal')").groupby(['reader','center'])[metric].mean().unstack()
        im=ax.imshow(table,cmap='Blues' if metric=='auroc' else 'Blues_r',aspect='auto')
        ax.set_xticks(range(5),table.columns,rotation=25);ax.set_yticks(range(5),table.index)
        ax.set_title('Log loss (lower)' if metric=='logloss' else 'AUROC (higher)')
        for (i,j),v in np.ndenumerate(table.values):
            ax.text(j,i,f'{v:.3f}',ha='center',va='center',color='white' if np.mean(im.cmap(im.norm(v))[:3])<.52 else '#102638')
    save(fig,'06_readers','Partial-evidence performance by held-out center','Ordinary BCE  /  fixed and random averaged  /  original R0 raw, others calibrated on source cal')
