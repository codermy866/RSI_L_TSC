from .data import out,sites
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
plt.rcParams.update({'pdf.fonttype':42,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titlelocation':'left','axes.titleweight':'bold','axes.grid':False})
palette=['#145979','#d2632d','#348670','#915b9c','#606c82','#aa4057']
def read(name):return pd.read_csv(out/(name+'.csv'))
def save(fig,name,title,foot):
    fig.suptitle(title,x=.035,y=.99,ha='left',fontsize=15,color='#132f47',fontweight='bold')
    fig.text(.035,.016,foot,fontsize=9,color='#455667')
    fig.tight_layout(rect=(.01,.058,.99,.94))
    for ext in ['png','pdf']:fig.savefig(out/'figures'/(name+'.'+ext),dpi=300)
    plt.close(fig)
def figures():
    core="reader=='R1' and budget==4"
    m=read('mechanism').query(core+" and strata=='mod'").groupby('mod')[['C','K','G']].mean().loc[['HPV','TCT','Colpo','OCT']]
    ax=m.rename(columns={'C':'Correction','K':'Curvature','G':'Net gain'}).plot.bar(rot=0,color=palette,figsize=(8,5))
    ax.axhline(0,color='#222',lw=.8);ax.set(xlabel='',ylabel='Weighted log-loss units')
    save(ax.figure,'01_mechanism','Correction and curvature by service','Source OOF prefixes   /   within modality, then equal fold means   /   cost 0.025')
    rank=read('action_ranking').query(core).groupby('method')[['rho','tau','top1','regret']].mean()
    names=['M0','mask','Population','M1','M2','M3','M4','M5_noCK','M5','M6_fixed','M6']
    fig,ax=plt.subplots(1,2,figsize=(11,5.6),sharey=True)
    rank.loc[names,['rho','tau','top1']].plot.barh(ax=ax[0],color=palette,width=.82)
    rank.loc[names,'regret'].plot.barh(ax=ax[1],color=palette[3])
    ax[0].set(ylabel='',xlabel='Within-state correlation or hit rate');ax[1].set_xlabel('Mean one-step regret')
    ax[0].legend(['Spearman','Kendall','Top 1'],loc='upper left',bbox_to_anchor=(0,1.12),ncol=3,frameon=False)
    save(fig,'02_ranking','Action ranking on a common state bank','Held-out folds   /   correlations exclude STOP   /   regret includes STOP')
    s=read('solver').query(core+" and aggregation=='macro' and protocol=='stop'").set_index('method')
    fig,axes=plt.subplots(1,2,figsize=(11,6),sharey=True)
    order=s.sort_values('utility').index
    for ax,k in zip(axes,['utility','calls']):
        ax.scatter(s.loc[order,k],order,c=[palette[1] if m.startswith('M') else palette[0] for m in order],s=40)
        ax.set_xlabel('Macro utility' if k=='utility' else 'Mean calls');ax.grid(axis='y',alpha=.25)
    save(fig,'03_solver','Utility and evidence cost at budget four','Blue: comparators   /   orange: world-model family and direct estimators   /   STOP allowed')
    b=read('budget').query("reader=='R1' and aggregation=='macro' and protocol=='stop'")
    fig,axes=plt.subplots(1,2,figsize=(11,5))
    for i,meth in enumerate(['Fixed','BestStatic','M1','M2','M5','mask']):
        x=b[b.method==meth].sort_values('budget')
        for ax,k in zip(axes,['utility','calls']):
            ax.plot(x.budget,x[k],label=meth,color=palette[i],marker='o')
            ax.set(xlabel='Training and deployment budget',xticks=[1,2,4,6,8],ylabel=k)
    axes[1].legend(loc='center left',bbox_to_anchor=(1,0.5),frameon=False)
    save(fig,'04_budget','Retraining at each acquisition budget','Five held-out centers   /   three seeds   /   fixed cost per query')
    p=read('paired_differences').query("primary==True").copy()
    p['pair']=p.start+'   '+p.method+' vs '+p.reference
    fig,ax=plt.subplots(figsize=(9,5))
    for r in p.itertuples():
        ax.plot([r.low,r.high],[r.pair,r.pair],c=palette[0],lw=2)
        ax.scatter(r.estimate,r.pair,c=palette[1],zorder=3)
    ax.axvline(0,ls='--',lw=1,c='gray');ax.set_xlabel('Utility difference')
    save(fig,'05_paired','Paired effects of conditional modeling and conservative RSI','Center-equal estimates   /   2,000 patient bootstrap draws   /   marginal 95% intervals')
    r=read('rsi_rounds').query(core+" and aggregation=='macro' and protocol=='sample' and status=='deployed'")
    fig,axes=plt.subplots(1,2,figsize=(11,5),sharey=True)
    for ax,start in zip(axes,['M1','M5']):
        group=r[r.start==start];zero=group[group.method=='Frozen'].utility.iloc[0]
        for j,meth in enumerate(['FineTune','Short','Long','LongKL','Full','JointWM']):
            t=group[group.method==meth].sort_values('round')
            ax.plot(range(7),[zero]+t.utility.tolist(),label=meth,color=palette[j],marker='o',ms=4)
        ax.axhline(zero,ls='--',color='grey');ax.set_title(start);ax.set_xlabel('Round')
    axes[0].set_ylabel('Mean utility');axes[1].legend(loc='center left',bbox_to_anchor=(1,.5),frameon=False)
    save(fig,'06_recursion','Deployed policy after each development decision','Four common-random-number trajectories per patient   /   before final confirmation fallback')
    fig,ax=plt.subplots(figsize=(10,4.8))
    acc=read('acceptance').query(core+" and arm in ['Full','JointWM','GateKL','RobustNoKL']").copy()
    x=acc.groupby(['start','arm']).accepted.mean().unstack()
    x.plot.bar(ax=ax,rot=0,color=palette);ax.set(xlabel='Initial policy',ylabel='Accepted fraction',ylim=(0,1.05))
    save(fig,'07_acceptance','Development acceptance by update rule','Each bar summarizes 90 round decisions   /   includes repeated rejected proposals')
    fig,ax=plt.subplots(figsize=(8,5))
    z=p.set_index('pair')[sites]
    v=max(abs(z.values).max(),.01)
    ax.imshow(z,cmap='RdBu',vmin=-v,vmax=v,aspect='auto')
    ax.set_yticks(range(len(z)),z.index);ax.set_xticks(range(5),sites,rotation=20)
    for (i,j),x in np.ndenumerate(z.values):ax.text(j,i,f'{x:+.3f}',ha='center',va='center',color='white' if abs(x)>.65*v else '#111')
    save(fig,'08_centers','Primary utility differences across centers','Blue favors the first method   /   red favors the comparator')
    fig,axes=plt.subplots(1,2,figsize=(10,4.8))
    z=read('planning').query(core+" and aggregation=='macro'")
    for ax,k in zip(axes,['utility','calls']):
        z.pivot(index='method',columns='protocol',values=k).plot(ax=ax,marker='o',linestyle='none',color=palette,ms=8)
        ax.set_xticks(range(4),sorted(z.method.unique()),rotation=15);ax.set(xlabel='',ylabel=k)
    save(fig,'09_planning','One step, precommitment and adaptive planning','M6_pair and M6_fixed use matched two-action blocks   /   M6 replans at every step')
