from .stats import *
def extra_stats():
 a=pd.read_parquet(D/'private/patients.parquet').query("mode=='vision'")
 assert len(a)==70*935
 rng=np.random.default_rng(699);rows=[]
 for strict,g in a.groupby('strict'):
  v=g.pivot(index=['idx','center','y'],columns='method',values='utility').reset_index()
  W=np.zeros((2000,len(v)))
  for (s,y),idx in v.groupby(['center','y']).groups.items():
   W[:,idx]=rng.multinomial(len(idx),np.full(len(idx),1/len(idx)),2000)/(5*sum(v.center==s))
  for k in ['S1','S2','S3_16','S3_32','S3_64','S4','S5','mean','var','scan']:
   for ref in (['pair','S3_64'] if k in ['mean','var','scan'] else ['pair']):
    delta=v[k]-v[ref];by=delta.groupby(v.center).mean();b=W@delta;lo,hi=np.quantile(b,[.025,.975]);mu=by.mean()
    rows.append(dict(strict=strict,method=k,ref=ref,effect=mu,low=lo,high=hi,p=(1+sum(abs(b-mu)>=abs(mu)-1e-12))/2001,**by.to_dict()))
 tab=pd.DataFrame(rows).sort_values('p');tab['holm']=np.minimum(1,np.maximum.accumulate(tab.p.values*np.arange(len(tab),0,-1)));save(tab,'vision_pairs')
