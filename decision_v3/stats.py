from .data import *
from sklearn.metrics import roc_auc_score,average_precision_score
from scipy.stats import rankdata

keys=['reader','budget','start','protocol','method','round','status']
cols=['p','loss','calls','utility','pred','stop','regret','decisions','HPV','TCT','OCT','Colpo']
def metrics(df):
    p=df.p.values;y=df.y.values
    dec=df.pred.values
    ll=probability_loss(y,p,2)
    return dict(n=len(y),positive=y.sum(),auroc=roc_auc_score(y,p),auprc=average_precision_score(y,p),
        brier=np.mean((p-y)**2),ece=np.abs(np.bincount(np.minimum(9,(p*10).astype(int)),weights=p-y)).sum()/len(y),
        sensitivity=dec[y==1].mean(),specificity=1-dec[y==0].mean(),
        f1=2*dec[y==1].sum()/(dec.sum()+y.sum()),ensemble_loss=ll.mean(),
        ordinary=probability_loss(y,p,1).mean(),**df[cols[1:]].mean().to_dict())

def summarize(df):
    assert df.groupby(keys+['idx'],dropna=False).size().eq(3).all()
    a=df.groupby(keys+['center','idx','y'],as_index=False)[cols].mean()
    sums=[];per=[]
    for k,g in a.groupby(keys):
        kv=dict(zip(keys,k));assert len(g)==935 and g.y.sum()==273,k
        entries=[dict(center=site,**metrics(t)) for site,t in g.groupby('center')]
        per.extend([{**kv,**r} for r in entries])
        summary=pd.DataFrame(entries).set_index('center')
        for kind in ['macro','weighted','worst','sd']:
            if kind=='macro':v=summary.mean()
            if kind=='weighted':v=summary.multiply(summary.n,axis=0).sum()/935
            if kind=='sd':v=summary.std()
            if kind=='worst':v={k:(s.max() if k in ['loss','calls','regret','brier','ece','ordinary','ensemble_loss'] else s.min()) for k,s in summary.items()}
            sums.append({**kv,'aggregation':kind,**dict(v),'n':935,'positive':273})
    seed=df.groupby(keys+['seed','center'],as_index=False)[['utility','calls','loss']].mean().groupby(keys+['seed'],as_index=False)[['utility','calls','loss']].mean()
    seed.to_csv(out/'seed_metrics.csv',index=False)
    byseed=seed.groupby(keys).utility.std().rename('seed_sd').reset_index()
    table=pd.DataFrame(sums).merge(byseed,on=keys)
    pd.DataFrame(per).to_csv(out/'by_center.csv',index=False)
    return a,table

def bootstrap(a):
    rng=np.random.default_rng(2026)
    index=a[['center','idx','y']].drop_duplicates().sort_values(['center','idx'])
    assert len(index)==935
    weight={}
    for k,g in index.groupby('center'):
        w=np.zeros((2000,len(g)))
        for i in g.groupby('y').indices.values():w[:,i]=rng.multinomial(len(i),np.ones(len(i))/len(i),size=2000)
        weight[k]=w
    blocks={k:g.sort_values(['center','idx']) for k,g in a.groupby(keys)}
    rows=[];absolute=[];cache={}
    def one(k):
        if k in cache:return cache[k]
        result={}
        for site,df in blocks[k].groupby('center'):
            y=df.y.to_numpy().astype(bool);p=df.p.to_numpy()
            order=np.argsort(-p);end=np.r_[np.flatnonzero(np.diff(p[order])),len(p)-1]
            w=np.vstack([np.ones(len(p)),weight[site]])
            tp=np.cumsum(w[:,order]*y[order],1)[:,end]
            tot=np.cumsum(w[:,order],1)[:,end]
            fp=tot-tp;d=np.diff(tp,axis=1,prepend=0);pos=y.sum();neg=len(y)-pos
            auc=(d*(neg-fp+.5*np.diff(fp,axis=1,prepend=0))).sum(1)/pos/neg
            ap=(d*tp/np.maximum(1,tot)).sum(1)/pos
            assert np.isclose(auc[0],roc_auc_score(y,p)) and np.isclose(ap[0],average_precision_score(y,p))
            result[site]=np.c_[w@df[['utility','calls','loss']].values/len(df),auc,ap]
        r=np.stack([v for v in result.values()])
        cache[k]=r
        macro=r.mean(0)
        for j,name in enumerate(['utility','calls','loss','auroc','auprc']):
            lo,hi=np.quantile(macro[1:,j],[.025,.975])
            absolute.append(dict(**dict(zip(keys,k)),metric=name,estimate=macro[0,j],low=lo,high=hi))
        return r
    def contrast(l,r,primary=False):
        v=one(l)-one(r);avg=v.mean(0)
        for j,name in enumerate(['utility','calls','loss','auroc','auprc']):
            lo,hi=np.quantile(avg[1:,j],[.025,.975])
            p=(1+np.sum(abs(avg[1:,j]-avg[0,j])>=abs(avg[0,j])))/2001
            rows.append(dict(reader=l[0],budget=l[1],start=l[2],protocol=l[3],method=l[4],round=l[5],status=l[6],reference=r[4],ref_round=r[5],ref_status=r[6],metric=name,primary=primary and name=='utility',estimate=avg[0,j],low=lo,high=hi,p=p,**dict(zip(sites,v[:,0,j]))))
    for k in blocks:
        if k[1]==4 and k[2]=='A':one(k)
    for reader in ['R1','R2']:
        for budget in (cfg['budgets'] if reader=='R1' else [4]):
            for mode in ['stop','strict']:
                def A(m):return (reader,budget,'A',mode,m,0,'deployed')
                for ref in ['M1','BestStatic','Fixed','HPV_First','Clinical_First','mask','M2','Population','Clinical_Only','CostMatchFixed','CostMatchRandom','PPO','DIME']:
                    if A(ref) in blocks:contrast(A('M5'),A(ref),reader=='R1' and budget==4 and mode=='stop' and ref in ['M1','BestStatic'])
                if budget==4:
                    for l,r in [('M6','M5'),('M6_pair','M6_fixed'),('M6_pair','M5'),('M5','M4'),('M5','M5_noCK'),('M5_noCK','M4'),('M3','M1'),('M2','M1'),('M5','M0'),('M1','BestStatic'),('M6','BestStatic')]:
                        if A(r) in blocks and A(l) in blocks:contrast(A(l),A(r))
        for start in ['M1','M5']:
            def B(m,k=-1,status='final',mode='sample'):return (reader,4,start,mode,m,k,status)
            frozen=B('Frozen',0,'deployed')
            for ref in ['Frozen','FineTune','Short','Long','LongKL','RobustNoKL','GateKL','JointWM','Ungated']:
                if ref=='Frozen' or B(ref) in blocks:
                    contrast(B('Full'),frozen if ref=='Frozen' else B(ref),reader=='R1' and ref in ['Frozen','FineTune'])
                    if ref!='Frozen':contrast(B(ref),frozen)
            if reader=='R1':
                contrast(B('Long'),B('Short'))
                contrast(B('Full',1,'candidate'),B('FineTune',1,'candidate'))
                contrast(B('Full',6,'candidate'),frozen)
                contrast(B('Full',-2,'selected'),frozen)
                contrast(B('LongKL'),B('Long'))
            for k in [1,2,4,6]:contrast(B('Full',k,'deployed'),frozen)
    def legacy(m):return ('R1',4,'PPO_World','greedy',m,0 if m=='Frozen' else 6,'deployed')
    for m in ['LegacyFixed','LegacyJoint','LegacyError']:contrast(legacy(m),legacy('Frozen'))
    contrast(legacy('LegacyError'),legacy('LegacyJoint'))
    tab=pd.DataFrame(rows)
    for flag,ix in tab.groupby('primary').groups.items():
        ix=tab.loc[ix].sort_values('p').index
        tab.loc[ix,'holm']=np.minimum(1,np.maximum.accumulate(tab.loc[ix,'p'].values*np.arange(len(ix),0,-1)))
    tab.to_csv(out/'paired_differences.csv',index=False)
    pd.DataFrame(absolute).to_csv(out/'intervals.csv',index=False)
