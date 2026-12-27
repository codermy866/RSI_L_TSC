"""Measure predictive information and decision information separately."""
from .study import *
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
def measure(site,seed):
 e,w,y=setup(site,seed,4)
 tr,te=[build5(e,w,e.s[r],4,2,'fixed') for r in ['train','test']]
 label(tr,e,y)
 outcomes={};plans={}
 for kind in ['blind','risk','feedback']:
  def inputs(t):
   return t.x if kind=='blind' else np.c_[t.x,t.f[:,:3] if kind=='risk' else t.f]
  X=inputs(tr);Z=inputs(te)
  lr=make_pipeline(StandardScaler(),LogisticRegression(C=.01,max_iter=1000)).fit(X,tr.y)
  outcomes[kind]=lr.predict_proba(Z)[:,1]
  plans[kind]=make_pipeline(StandardScaler(),Ridge(alpha=len(tr.i))).fit(X,tr.target).predict(Z)
 label(te,e,y);row=np.arange(len(te.i));records=[]
 for k,p in outcomes.items():
  h=plans[k];idx=choose(h);adj=te.u[row,idx]
  records.append(pd.DataFrame(dict(idx=te.i,site=site,seed=seed,model=k,y=te.y,prob=p,logloss=probability_loss(te.y,p,1),mse=np.mean((h-te.target)**2,1),utility=adj,margin=np.diff(np.sort(np.c_[np.zeros(len(p)),h],1)[:,-2:],axis=1).ravel(),opportunity=te.target.max(1).clip(0))))
 return pd.concat(records)
def run_diagnostics():
 df=pd.concat([measure(s,k) for s in spec['centers'] for k in spec['seeds']])
 df.to_parquet(root/'private/probe.parquet')
 x=df.groupby(['model','site','idx','y'],as_index=False).mean(numeric_only=True)
 rows=[]
 for (model,site),t in x.groupby(['model','site']):
  rows.append(dict(model=model,site=site,auc=roc_auc_score(t.y,t.prob),**t[['logloss','mse','utility','margin','opportunity']].mean().to_dict()))
 pd.DataFrame(rows).to_csv(root/'probes.csv',index=False)
if __name__=='__main__':run_diagnostics()
