"""Account for changes in the same network before seed aggregation."""
import pandas as pd
def decompose(root):
 parts=[]
 for f in sorted((root/'private').glob('*_fixed_4_2/eval.parquet')):
  site,seed,*_=f.parent.name.split('_')
  g=pd.read_parquet(f);v=g.pivot(index='idx',columns='method',values='utility')
  d=v.joint-v.hidden
  x=g[g.method=='joint'].set_index('idx').change
  assert d[x==0].abs().max()<1e-9
  parts.append(pd.DataFrame(dict(change=x,better=d>1e-9,worse=d< -1e-9,positive=d.clip(lower=0),negative=d.clip(upper=0),net=d,site=site,seed=int(seed))))
 assert len(parts)==15
 a=pd.concat(parts).groupby(['site','seed']).mean().groupby('site').mean()
 assert (a.net-a.positive-a.negative).abs().max()<1e-9
 a.loc['macro']=a.mean()
 a.to_csv(root/'change_decomposition.csv')
 return a
