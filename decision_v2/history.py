from .common import *
from scripts.world_results import records
import joblib
from rsi_tsc.replay import observed_features
audit=[]
for path,h,c,s in folds():
    reader=joblib.load(path/'reader.joblib')
    lr=reader[-1];test=s['test'];train=s['train']
    assert not c.available[:,5:8].any() and c.available[:,2:5].all() and c.available[:,8:].all()
    e=c.evidence.copy()
    i=np.flatnonzero(c.available[:,:2].all(1))[0]
    mask=np.zeros((1,20),bool);mask[0,:2]=True
    a=observed_features(c,[i],mask)
    c.evidence[i,[0,1]]=c.evidence[i,[1,0]]
    assert np.array_equal(a,observed_features(c,[i],mask))
    c.evidence=e
    audit.append(dict(center=h['args']['holdout'],seed=h['args']['seed'],n=len(test),positive=c.labels[test].sum(),hpv=c.available[test,0].sum(),tct=c.available[test,1].sum(),both=c.available[test,:2].all(1).sum(),train=len(train),width=lr.n_features_in_,penalty='L2' if lr.l1_ratio==0 else lr.penalty,C=lr.C,iters=lr.n_iter_[0],max_iter=lr.max_iter,coef_norm=np.linalg.norm(lr.coef_),reader_exchange_invariant=True))
pd.DataFrame(audit).to_csv(out/'protocol_audit.csv',index=False)
parts=[[],[],[]]
for stage in ['solver','budget2','budget6','rsi2','rsi6']:
    d=pd.concat(records(stage),ignore_index=True)
    keys=['stage','scenario','budget','method']
    assert d.groupby(keys+['center','id']).seed.nunique().eq(3).all()
    for path,h,c,s in folds(stage):
        a=pd.read_csv(path/'summary.csv')
        g=d[(d.seed==h['args']['seed'])&(d.center==h['args']['holdout'])].groupby(['scenario','method']).utility.mean()
        for t in a.itertuples():
            assert np.isclose(t.utility,g[t.scenario,t.method])
    for p,r in zip(parts,aggregate(d,keys)):p.append(r)
    print(stage,len(d),flush=True)
for p,f in zip(parts,['utility_decomposition','extreme_loss_audit','calibration_by_center']):
    pd.concat(p).to_csv(out/(f+'.csv'),index=False)
