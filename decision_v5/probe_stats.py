from .stats import *
def auc(p,y,w):
 order=np.argsort(-p);end=np.r_[np.flatnonzero(np.diff(p[order])),len(p)-1]
 tp=np.cumsum(w[:,order]*y[order],axis=1)[:,end]
 fp=np.cumsum(w[:,order]*(1-y[order]),axis=1)[:,end]
 v=(np.diff(tp,axis=1,prepend=0)*(fp[:,-1:]-fp+.5*np.diff(fp,axis=1,prepend=0))).sum(1)/(tp[:,-1]*fp[:,-1])
 assert np.isclose(v[0],roc_auc_score(y,p))
 return v
def probe_stats():
 x=pd.read_parquet(root/'private/probe.parquet')
 x=x.groupby(['idx','site','model','y'],as_index=False).mean(numeric_only=True)
 z=[];rng=np.random.default_rng(913)
 for s,g in x.groupby('site'):
  df=g.query("model=='blind'").sort_values('idx')
  y=df.y.to_numpy()
  w=np.ones((2001,len(y)))
  for j in [0,1]:
   a=y==j;w[1:,a]=rng.multinomial(a.sum(),np.ones(a.sum())/a.sum(),size=2000)
  v=[]
  for name in ['blind','risk','feedback']:
   d=g[g.model==name].sort_values('idx');assert np.array_equal(d.idx,df.idx)
   v.append(np.c_[auc(d.prob.to_numpy(),y,w),w@d[['logloss','mse','utility']].to_numpy()/len(d)])
  z.append(np.array(v))
 z=np.array(z);rows=[]
 for j,k in enumerate(['risk','feedback'],1):
  for l,m in enumerate(['auc','logloss','mse','utility']):
   d=z[:,j,:,l]-z[:,0,:,l];x=d.mean(0);b=x[1:];lo,hi=np.quantile(b,[.025,.975])
   rows.append(dict(model=k,metric=m,delta=x[0],low=lo,high=hi,positive=(d[:,0]>0).sum(),p=(1+sum(abs(b-x[0])>=abs(x[0])))/2001))
 t=pd.DataFrame(rows).sort_values('p')
 t['holm']=np.minimum(1,np.maximum.accumulate(t.p.values*np.arange(len(t),0,-1)))
 save(t,'probe_contrasts');print(t.round(5))
if __name__=='__main__':probe_stats()
