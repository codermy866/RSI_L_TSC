from .stats import *
def process():
 def read(file):
  a=list((D/'private').glob('main_*_4/'+file+'.parquet'));assert len(a)==15
  return pd.concat(pd.read_parquet(f) for f in a)
 g=read('horizon').groupby(['period','first','tail','idx','center','y'],as_index=False).mean(numeric_only=True)
 save(g.groupby(['period','first','tail','center'],as_index=False)[['fixed','adaptive','effect','changed']].mean(),'horizon_center')
 v=g.pivot(index=['idx','center','y'],columns=['period','first','tail'],values='effect')
 v.columns=['_'.join(map(str,c)) for c in v.columns];v=v.reset_index()
 v['horizon_interaction']=v['4_rank_rank']-v['2_rank_rank']
 v['tail_interaction']=v['2_rank_look']-v['2_rank_rank']
 v['first_interaction']=v['2_look_look']-v['2_rank_look']
 rng=np.random.default_rng(217);W=np.zeros((2000,len(v)))
 for (s,y),idx in v.groupby(['center','y']).groups.items():
  W[:,idx]=rng.multinomial(len(idx),np.full(len(idx),1/len(idx)),2000)/(5*sum(v.center==s))
 out=[]
 for name in v.columns[3:]:
  z=v[name];by=z.groupby(v.center).mean();b=W@z;lo,hi=np.quantile(b,[.025,.975]);mu=by.mean()
  out.append(dict(contrast=name,effect=mu,low=lo,high=hi,p=(1+sum(abs(b-mu)>=abs(mu)-1e-12))/2001,**by.to_dict()))
 tab=pd.DataFrame(out).sort_values('p');tab['holm']=np.minimum(1,np.maximum.accumulate(tab.p.values*np.arange(len(tab),0,-1)));save(tab,'horizon')
 save(read('rollout').groupby(['center','strict'],as_index=False)[metrics[:-1]].mean(),'rollout')
if __name__=='__main__':process()
