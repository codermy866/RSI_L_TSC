"""Exact within-prefix action relocation, preserving the number and identity of chosen plans."""
from .study import *
def group_score(U,A,x,seed):
 # patients x seeds x actions, and a patient permutation shared across seeds
 groups={}
 for i,key in enumerate(x):groups.setdefault(key,[]).append(i)
 n,R=A.shape;u=lambda a:U[np.arange(n)[:,None],np.arange(R),a].mean(1)
 real=u(A);null=np.zeros(n);fit=np.zeros(n);eligible=np.zeros(n,bool);changed=np.zeros(n)
 rng=np.random.default_rng(seed);samples=np.zeros(2000);var=0.
 for g in groups.values():
  # M[i,j] assigns donor j's whole vector of seeded choices to recipient i
  mat=np.stack([U[g,r][:,A[g,r]] for r in range(R)]).mean(0)
  assert np.allclose(mat.diagonal(),real[g])
  null[g]=mat.mean(1)
  fit[g]=U[g].mean(0).max(1).mean()
  size=len(g)
  if size==1:continue
  eligible[g]=True
  changed[g]=(A[g,None,:]!=A[None,g,:]).mean((1,2))
  centered=mat-mat.mean(0)-mat.mean(1)[:,None]+mat.mean()
  var+=(centered**2).sum()/(size-1)
  samples+=mat[np.arange(size),rng.random((2000,size)).argsort(1)].sum(1)
 z=real-null;assert z[~eligible].sum()==0
 samples=(real[eligible].sum()-samples)/n
 return dict(n=n,eligible=eligible.sum(),distinct=len(groups),effect=z.mean(),matched=z[eligible].mean(),movement=changed.mean(),real=real.mean(),relocated=null.mean(),empirical_best_blind=fit.mean(),vs_hindsight_blind=(real-fit).mean(),assignment_sd=np.sqrt(var)/n,mc_sd=samples.std(),reference_p=(1+np.sum(samples<=1e-12))/2001),z,eligible
def main():
 results=[];details=[]
 for site in spec['centers']:
  u=[];a=[];keys=[]
  for seed in spec['seeds']:
   f=root/'private'/f'{site}_{seed}_fixed_4_2'
   if not (f/'DONE').exists():raise RuntimeError('missing frozen job')
   e,w,y=setup(site,seed,4)
   t=build5(e,w,e.s['test'],4,2,'fixed')
   pack=torch.load(f/'model.pt',weights_only=False,map_location='cuda')
   action=choose(estimate(pack['joint'],t.x,t.f))
   a.append(action);keys.append(t.x)
   label(t,e,y);u.append(t.u)
   before=pd.read_parquet(f/'eval.parquet').query("method=='joint'").set_index('idx').loc[t.i]
   assert np.allclose(t.u[np.arange(len(a[-1])),action],before.utility)
  x=[tuple(v) for v in np.hstack(keys)]
  info,z,ok=group_score(np.stack(u,1),np.stack(a,1),x,2017)
  results.append(dict(site=site,**info))
  details.append(pd.DataFrame(dict(idx=t.i,site=site,y=t.y,eligible=ok,delta=z)))
 pd.DataFrame(results).to_csv(root/'exact_assignment.csv',index=False)
 pd.concat(details).to_parquet(root/'private/exact.parquet',index=False)
if __name__=='__main__':main()
