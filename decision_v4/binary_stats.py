from .stats import *
def secondary():
 fs=list((D/'private').glob('main_*_4/binary.parquet'));assert len(fs)==15
 a=pd.concat(pd.read_parquet(f) for f in fs)
 g=a.groupby(['strict','method','center','idx','y'],as_index=False).mean(numeric_only=True)
 save(g.groupby(['strict','method','center'],as_index=False)[metrics[:-1]].mean(),'binary_center')
 save(g.groupby(['strict','method','center'])[metrics[:-1]].mean().groupby(['strict','method']).mean().reset_index(),'binary_means')
 save(pd.concat(pd.read_csv(f.with_suffix('.csv')) for f in fs),'binary_diagnostics')
 rng=np.random.default_rng(417);rows=[]
 for strict,t in g.groupby('strict'):
  v=t.pivot(index=['idx','center','y'],columns='method',values='utility').reset_index()
  W=np.zeros((2000,len(v)))
  for (s,y),idx in v.groupby(['center','y']).groups.items():
   W[:,idx]=rng.multinomial(len(idx),np.full(len(idx),1/len(idx)),2000)/(5*sum(v.center==s))
  for l,r in [('P1','P0'),('A2','P0'),('A2','P1'),('A2','Rate'),('A2','Timing'),('A2','abs'),('A2','A1'),('Oracle','P0')]:
   if r not in v:continue
   delta=v[l]-v[r];by=delta.groupby(v.center).mean();b=W@delta;lo,hi=np.quantile(b,[.025,.975]);mu=by.mean()
   rows.append(dict(strict=strict,method=l,ref=r,effect=mu,low=lo,high=hi,p=(1+sum(abs(b-mu)>=abs(mu)-1e-12))/2001,**by.to_dict()))
 tab=pd.DataFrame(rows).sort_values('p');tab['holm']=np.minimum(1,np.maximum.accumulate(tab.p.values*np.arange(len(tab),0,-1)));save(tab,'binary_pairs')
if __name__=='__main__':secondary()
