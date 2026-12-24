import os,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
from rsi_tsc.data import load_cohort,file_sha256
from rsi_tsc.replay import probability_loss
root=Path(os.environ['ROOT'])
out=Path(os.environ['V2'])
work=Path(os.environ['WORK'])
def folds(stage='solver'):
    jobs=sorted((root/stage).glob('*/DONE'))
    assert len(jobs)==15
    for done in jobs:
        path=done.parent/done.read_text()
        h=json.loads((path/'protocol.json').read_text())
        assert h['sha256']==file_sha256(os.environ['DATA'])
        c=load_cohort(os.environ['DATA'],h['config'])
        split={k:np.array(v) for k,v in h['partitions'].items()}
        assert sorted(sum(h['partitions'].values(),[]))==list(range(len(c.ids)))
        assert set(split['test'])==set(np.flatnonzero(c.centers==h['args']['holdout']))
        yield path,h,c,split

def metrics(d):
    y=d.y.to_numpy(int);p=d.p.to_numpy()
    bins=np.minimum((p*10).astype(int),9)
    ece=np.abs(np.bincount(bins,weights=y-p)).sum()/len(y)
    pos=y==1
    ll=probability_loss(y,p,1)
    return dict(n=len(y),positive=y.sum(),prevalence=y.mean(),mean_p=p.mean(),auroc=roc_auc_score(y,p),auprc=average_precision_score(y,p),brier=np.mean((y-p)**2),ece=ece,logloss=d.ll.mean(),weighted=d.wl.mean(),positive_loss=d.ll[pos].mean(),negative_loss=d.ll[~pos].mean(),calls=d.calls.mean(),cost=d.calls.mean()*.025,utility=d.utility.mean(),ensemble_logloss=ll.mean(),ensemble_weighted=probability_loss(y,p,2).mean(),overconfidence=np.maximum(p,1-p).mean()-np.mean((p>=.5)==y))
def aggregate(df,keys):
    df=df.copy()
    df['ll']=probability_loss(df.y.values,df.p.values,1)
    df['wl']=probability_loss(df.y.values,df.p.values,2)
    assert np.allclose(df.utility,-df.wl-.025*df.calls)
    g=df.groupby(keys+['center','id','y'],as_index=False)[['p','ll','wl','calls','utility']].mean()
    res=[];tails=[];curves=[]
    for k,d in g.groupby(keys):
        base=dict(zip(keys,k))
        sites=[]
        for site,t in list(d.groupby('center'))+[('pooled',d)]:
            r=metrics(t)
            if site!='pooled':sites.append(r)
            res.append(dict(**base,center=site,**r))
            for kind in ['ll','wl']:
                values=np.sort(t[kind].values)[::-1]
                tails.append(dict(**base,center=site,loss=kind,**{'share_'+str(q):values[:int(np.ceil(len(values)*q/100))].sum()/values.sum() for q in [1,5,10]}))
            for j,z in t.groupby(np.minimum((t.p*10).astype(int),9)):
                curves.append(dict(**base,center=site,bin=int(j),n=len(z),pred=z.p.mean(),observed=z.y.mean()))
        macro=pd.DataFrame(sites).mean().to_dict()
        macro.update(n=len(d),positive=d.y.sum())
        res.append(dict(**base,center='macro',**macro))
    return tuple(map(pd.DataFrame,[res,tails,curves]))
