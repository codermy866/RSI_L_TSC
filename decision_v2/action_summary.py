from .common import *
from scipy.stats import spearmanr,kendalltau
modlist=['HPV','TCT','Colposcopy','OCT']
def collect(prefix):
    files=list(work.glob(f'{prefix}_*.csv.gz'))
    assert len(files)==15
    return pd.concat([pd.read_csv(p) for p in sorted(files)],ignore_index=True)
r=collect('rank')
k=['center','seed']
def summarize(d,keys,cols):
    f=d.groupby(k+keys)[cols].mean().reset_index()
    return pd.concat([f.groupby(['center']+keys)[cols].mean().reset_index(),f.groupby(keys)[cols].mean().reset_index().assign(center='macro'),d.groupby(keys)[cols].mean().reset_index().assign(center='pooled')])
cols=['rho','tau','top','regret','oracle','realized','stop']
pd.concat([summarize(r,['scale'],cols).assign(depth='all'),summarize(r,['scale','depth'],cols)]).to_csv(out/'action_ranking.csv',index=False)
ch=collect('chosen')
summarize(ch,['method'],['net','regret','top']).to_csv(out/'decision_regret.csv',index=False)
rates=[]
for mod in modlist:
    temp=ch.assign(available=ch['has_'+mod],chosen=ch['mod']==mod)
    f=temp.groupby(k+['method'])[['available','chosen']].mean().reset_index()
    f['conditional']=f.chosen/f.available
    rates.append(f.assign(mod=mod))
pd.concat(rates).to_csv(out/'service_rates.csv',index=False)
p=ch[ch['mod']!='STOP']
marg=p.groupby(k+['method','mod','streak']).net.agg(['size','mean']).reset_index()
marg.to_csv(out/'consecutive_gain.csv',index=False)
p.groupby(['method','mod','streak']).net.agg(['size','mean']).reset_index().to_csv(out/'marginal_pooled.csv',index=False)
by=[];match=[];scatter=[]
for f in sorted(work.glob('candidates_*.csv.gz')):
    d=pd.read_csv(f)
    for scale,z in d.groupby('scale'):
        site=z.center.iloc[0];seed=z.seed.iloc[0];n=z.state.nunique()
        best=z.loc[z.groupby(['state','mod']).ig.idxmax()].pivot(index='state',columns='mod',values=['ig','net'])
        for mod in modlist:
            a=z[z['mod']==mod]
            avail=a.state.nunique()
            b=best.dropna(subset=[('ig',mod),('ig','Colposcopy')])
            match.append(dict(center=site,seed=seed,scale=scale,mod=mod,n=len(b),ig_difference=(b.ig[mod]-b.ig.Colposcopy).mean(),net_difference=(b.net[mod]-b.net.Colposcopy).mean()))
            by.append(dict(center=site,seed=seed,scale=scale,mod=mod,states=n,candidates=len(a),availability=avail/n,chosen=a.selected.sum()/n,conditional=a.selected.sum()/avail,spearman=spearmanr(a.ig,a.net).statistic,kendall=kendalltau(a.ig,a.net).statistic,**a[['ig','sd','pred_delta','real_delta','gain','net','profitable']].mean().to_dict()))
            if scale=='scaled':scatter.append(a.sample(min(300,len(a)),random_state=17)[['mod','ig','net']])
pd.DataFrame(by).to_csv(out/'modality_value_audit.csv',index=False)
pd.DataFrame(match).to_csv(out/'matched_colpo.csv',index=False)
pd.concat(scatter).to_csv(work/'scatter.csv',index=False)
print(len(r)//2,len(ch),len(p),sum(x['candidates'] for x in by)//2)
