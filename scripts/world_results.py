"""Local only. Aggregate complete LOCO grids, keeping individual records in memory."""
from pathlib import Path
import os,json,joblib
import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from rsi_tsc.data import load_cohort,file_sha256
from rsi_tsc.replay import observed_features,probability_loss
root=Path(os.environ['ROOT'])
dest=Path('results/world_model_v1')
world=[];history=[];residual=[]
def records(stage,partial=False):
    jobs=sorted((root/stage).glob('*/DONE'))
    assert (partial and jobs) or len(jobs)==15,stage
    for done in jobs:
        path=done.parent/done.read_text()
        protocol=json.load(open(path/'protocol.json'))
        args=protocol['args'];cfg=protocol['config'];s=args['seed'];site=args['holdout']
        assert not args['dev_only'] and protocol['sha256']==file_sha256(os.environ['DATA'])
        c=load_cohort(os.environ['DATA'],cfg)
        ids=np.array(protocol['partitions']['test'])
        lookup={c.ids[i]:i for i in ids}
        assert set(ids)==set(np.flatnonzero(c.centers==site))
        rd=joblib.load(path/'reader.joblib')
        diag=json.load(open(path/'world_fit.json'))
        world.append(dict(stage=stage,center=site,seed=s,first=diag['train_nll'][0],last=diag['train_nll'][-1],**{k:v for k,v in diag.items() if isinstance(v,float)}))
        for arm,logs in json.load(open(path/'evolution.json')).items():
            last=None
            for r in logs:
                chosen=r['selected']
                history.append(dict(stage=stage,center=site,seed=s,arm=arm,round=r['round'],selected=chosen,active=int(chosen is not None),accepted=int(np.argmax(r['confirmation'])==2 and chosen is not None),updated=int(r['updated']),pairs=r['preference_pairs'],best_gain=max(r['discovery']),verify=max(r['verification'].values(),default=0),confirm=max(r['confirmation']),scale=json.dumps(r['world_feedback']),gains=json.dumps(r['discovery'])))
                last=chosen
        groups={};thresholds=set();err={}
        for r in map(json.loads,open(path/'traces.jsonl')):
            assert r['stage']=='heldout' and r['center']==site and r['seed']==s
            i=lookup[r['patient_id']];m=r['method'];scenario=r['scenario']
            thresholds.add(r['threshold'])
            budget=int(scenario[6:]) if scenario.startswith('budget') else args['budget']
            a=[t['action'] for t in r['trace'] if t['action']!='STOP']
            assert len(set(a))==len(a)==r['calls']<=budget and r['cin2_plus']==c.labels[i]
            assert all(c.available[i,c.slots.index(k)] for k in a)
            if scenario=='no_colpo':assert not any(k.startswith('colpo') for k in a)
            for step in r['trace']:
                if 'risk_residual' in step:
                    err.setdefault((m,scenario,step['action']),[]).append(step['risk_residual'])
            group=groups.setdefault((m,scenario,budget),{})
            assert i not in group
            group[i]=(a,r['probability'],r['reason']=='stop')
        for (m,sc,k),v in err.items():
            residual.append(dict(stage=stage,center=site,seed=s,scenario=sc,method=m,slot=k,n=len(v),bias=np.mean(v),rmse=np.sqrt(np.mean(np.square(v)))))
        assert len(thresholds)==1
        th=thresholds.pop()
        for m in ['initial_only','all_evidence']:
            groups[m,'original',args['budget']]={}
        for (m,scenario,budget),group in groups.items():
            ref=m in ['initial_only','all_evidence']
            if ref:
                seen=c.available[ids] if m=='all_evidence' else np.zeros_like(c.available[ids])
                stop=np.full(len(ids),np.nan)
            else:
                assert set(group)==set(ids)
                seen=np.array([[k in group[i][0] for k in c.slots] for i in ids])
                stop=np.array([group[i][2] for i in ids],float)
            prob=rd.predict_proba(observed_features(c,ids,seen))[:,1]
            if not ref:np.testing.assert_allclose(prob,[group[i][1] for i in ids],atol=1e-6)
            calls=seen.sum(1);y=c.labels[ids].astype(int)
            util=-probability_loss(y,prob,cfg['positive_weight'])-cfg['call_cost']*calls
            yield pd.DataFrame(dict(stage=stage,scenario=scenario,budget=budget,center=site,seed=s,method=m,id=c.ids[ids],y=y,p=prob,pred=(prob>=th).astype(float),calls=calls,early_stop=stop,utility=util,violation=np.nan if ref else (calls>budget).astype(float),**{name:seen[:,g].sum(1) for name,g in zip(['text','colpo','oct'],c.groups)}))

def metrics(d):
    y=d.y.to_numpy().astype(bool);a=d.pred.to_numpy()
    return dict(n=len(y),auroc=roc_auc_score(y,d.p),auprc=average_precision_score(y,d.p),sensitivity=a[y].mean(),specificity=1-a[~y].mean(),f1=2*a[y].sum()/(a.sum()+y.sum()),brier=((d.y-d.p)**2).mean(),**{k:d[k].mean() for k in ['calls','early_stop','utility','violation','text','oct','colpo']})
def aggregate(df,keys):
    return pd.DataFrame([dict(**dict(zip(keys,k)),**metrics(g)) for k,g in df.groupby(keys)])

def draws(df):
    """2,000 paired stratified draws using patient multiplicities and grouped score ties."""
    rng=np.random.default_rng(2026)
    batches={}
    for site,part in df.groupby('center'):
        w=part.set_index(['id','method']).unstack().sort_index()
        assert not w.p.isna().any().any()
        y=w.y.iloc[:,0].to_numpy(int);n=len(y)
        count=np.zeros((2001,n),dtype=float);count[0]=1
        for label in [0,1]:
            idx=np.flatnonzero(y==label)
            count[1:,idx]=rng.multinomial(len(idx),np.ones(len(idx))/len(idx),size=2000)
        batches[site]={}
        for m in w.p:
            p=w.p[m].to_numpy()
            order=np.argsort(-p)
            ends=np.r_[np.flatnonzero(np.diff(p[order])),n-1]
            tp=np.cumsum(count[:,order]*y[order],1)[:,ends]
            totals=np.cumsum(count[:,order],1)[:,ends]
            fp=totals-tp
            pos,neg=y.sum(),n-y.sum()
            dtp=np.diff(tp,axis=1,prepend=0)
            auc=(dtp*(neg-fp+.5*np.diff(fp,axis=1,prepend=0))).sum(1)/(pos*neg)
            ap=(dtp*tp/np.maximum(totals,1)).sum(1)/pos
            pred=w.pred[m].to_numpy()
            t=count@(y*pred);f=count@((1-y)*pred)
            batches[site][m]=np.stack([auc,ap,t/pos,1-f/neg,2*t/(pos+t+f),count@((p-y)**2)/n,*[count@w[k][m].to_numpy()/n for k in ['calls','early_stop','utility','violation']]],1)
    return batches

def intervals(df,stage):
    sims=draws(df)
    names=['auroc','auprc','sensitivity','specificity','f1','brier','calls','early_stop','utility','violation']
    weights=df.groupby('center').id.nunique()
    arms=list(next(iter(sims.values())))
    comparisons=[(a,'ppo') for a in arms if a!='ppo']+[('wm_two','wm_one'),('wm_two','wm_two_raw'),('wm_one','fixed_order')]
    if stage.startswith('rsi'):
        r=stage[3:]
        comparisons.extend([('joint_error'+r,'joint'+r),('joint'+r,'fixed'+r),('joint'+r,'frozen_solver'+r),('joint'+r,'improver'+r)])
    for a,b in [(k,None) for k in arms]+comparisons:
        vals=np.stack([v[a]-(v[b] if b else 0) for v in sims.values()])
        for avg,wt in [('macro',None),('weighted',weights.to_numpy())]:
            x=np.average(vals,axis=0,weights=wt)
            for j,k in enumerate(names):
                if not np.isfinite(x[0,j]):continue
                lo,hi=np.quantile(x[1:,j],[.025,.975])
                yield dict(stage=stage,method=a,reference=b,metric=k,average=avg,estimate=x[0,j],low=lo,high=hi)

def summarize(stages):
    seedrows=[];centers=[];ci=[];summ=[]
    base=['stage','scenario','budget','method']
    for stage in stages:
        df=pd.concat(records(stage),ignore_index=True)
        assert df.groupby(base+['center','id']).seed.nunique().eq(3).all()
        seedrows.append(aggregate(df,base+['center','seed']))
        merged=df.groupby(base+['center','id','y'],as_index=False).mean(numeric_only=True)
        site=aggregate(merged,base+['center'])
        centers.append(site)
        for key,g in site.groupby(base):
            assert len(g)==5 and g.n.sum()==935
            for avg in ['macro','weighted','sd','worst']:
                row=dict(zip(base,key),average=avg)
                for k in site.columns[len(base)+2:]:
                    vals=g[k]
                    row[k]=dict(macro=vals.mean(),weighted=np.average(vals,weights=g.n),sd=vals.std(),worst=vals.max() if k in ['calls','violation','brier'] else vals.min())[avg]
                summ.append(row)
        ci.extend(intervals(merged[merged.scenario=='original'],stage))
        print(stage,'verified',len(df),flush=True)
        pd.concat(seedrows).to_csv(dest/'results_by_seed.csv',index=False)
        pd.concat(centers).to_csv(dest/'results_by_center.csv',index=False)
        result=pd.DataFrame(summ)
        result[result.stage.isin(['solver','budget2','budget6'])].to_csv(dest/'results_by_budget.csv',index=False)
        result[(result.stage=='solver')&(result.scenario=='original')].to_csv(dest/'baseline_comparison.csv',index=False)
        pd.DataFrame(ci).to_csv(dest/'paired_bootstrap.csv',index=False)
        pd.DataFrame(world).merge(pd.read_csv(dest/'heldout_forecasts.csv').assign(stage='solver'),how='left',on=['center','seed','stage']).to_csv(dest/'world_model_prediction.csv',index=False)
        pd.DataFrame(residual).to_csv(dest/'service_residuals.csv',index=False)
        if history:
            logs=pd.DataFrame(history)
            logs['method']=logs.arm+logs['round'].astype(str)
            logs.merge(pd.concat(seedrows).query("stage.str.startswith('rsi')"),on=['stage','center','seed','method'],validate='1:1').to_csv(dest/'rsi_evolution.csv',index=False)
            result[result.stage.str.startswith('rsi')].to_csv(dest/'rsi_outcomes.csv',index=False)

def figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'pdf.fonttype':42,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors=['#17637b','#da782d','#509475']
    def save(ax,file,title,unit):
        ax.set_title(title,loc='left',pad=14);ax.set_ylabel(unit)
        fig=ax.figure
        fig.text(.01,.01,'LOCO   /   5 centers   /   seeds 17, 29, 43   /   budget 4',fontsize=8,color='#45566b')
        fig.tight_layout(rect=[0,.05,1,1])
        for ext in ['png','pdf']:fig.savefig(dest/(file+'.'+ext),dpi=300)
        plt.close(fig)
    w=pd.read_csv(dest/'heldout_forecasts.csv').groupby('center').mean(numeric_only=True)
    ax=w[['mean_rmse','rmse']].rename(columns={'mean_rmse':'Service mean','rmse':'World model'}).plot.bar(color=colors,rot=15,ylim=(0,None))
    save(ax,'01_error','Prediction error on held-out branches','Risk change RMSE (logit)')
    ax=w[['raw','scaled']].plot.bar(color=colors,rot=15,ylim=(0,1.05))
    ax.axhline(.90,color='#222222',ls='--',lw=1)
    ax.legend(loc='center left',bbox_to_anchor=(1,0.5))
    save(ax,'02_coverage','Held-out coverage before and after scaling','Empirical coverage')
    a=pd.read_csv(dest/'baseline_comparison.csv').query("average=='macro'").set_index('method').drop(['all_evidence','initial_only'])
    fig,ax=plt.subplots(figsize=(8,5))
    for i,(name,r) in enumerate(a.iterrows()):
        ax.scatter(r.calls,r.auroc,label=name,color=plt.cm.tab20(i/20),marker=['o','s','^'][i%3],s=58,alpha=.8)
    ax.set_xlabel('Mean calls');ax.legend(loc='center left',bbox_to_anchor=(1,0.5))
    save(ax,'03_cost','Discrimination and acquisition cost','Macro AUROC')
    ax=a[['text','oct','colpo']].plot.barh(stacked=True,color=colors,figsize=(8,5))
    ax.legend(loc='center left',bbox_to_anchor=(1,0.5))
    save(ax,'04_services','Mean calls by service','')
    save(a.loc[['wm_one','wm_two_raw','wm_two'],['auroc','auprc','sensitivity']].plot.bar(rot=0,color=colors,ylim=(0,1.15)),'05_planning','One-step and two-step planning','Macro score')
    if (dest/'rsi_outcomes.csv').exists():
        r=pd.read_csv(dest/'rsi_outcomes.csv').query("stage=='rsi6' and average=='macro'").copy()
        r[['arm','round']]=r.method.str.extract(r'^(joint_error|joint|frozen_solver|fixed|improver)([1-6])$')
        if r.arm.notna().any():
            rr=r.dropna(subset=['arm']).pivot(index='round',columns='arm',values='utility')
            save(rr.plot(marker='o',figsize=(8,5)),'06_rsi','Recursive workflow evaluation','Macro utility')
    h=pd.read_csv(dest/'results_by_center.csv').query("stage=='solver' and scenario=='original'").pivot(index='method',columns='center',values='auroc')
    fig,ax=plt.subplots(figsize=(7,6));im=ax.imshow(h.values,aspect='auto',cmap='Blues',vmin=0,vmax=1)
    ax.set_xticks(range(len(h.columns)),h.columns,rotation=20)
    ax.set_yticks(range(len(h)),h.index)
    for (i,j),v in np.ndenumerate(h.values):ax.text(j,i,f'{v:.3f}',ha='center',va='center',color='white' if v>.65 else '#162a38')
    save(ax,'07_centers','Held-out AUROC by center','')

if __name__=='__main__':
    import sys
    summarize(sys.argv[1:] or ['solver','budget2','budget6','rsi2','rsi6'])
    figures()
