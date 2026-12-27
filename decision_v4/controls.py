"""Secondary timing-only comparisons on the same frozen ternary tree."""
from .evolve import *
import sys
def binary(a):
 s=a.copy();s[:,2]=-1e6;return s
def process(site,k):
 f=D/'private'/f'main_{site}_{k}_4'
 e,w,y=setup(site,k,4);pack,rad,rounds,chosen=torch.load(f/'frozen.pt',weights_only=False,map_location='cuda')
 # jointly measured timing of a cached service and generator
 ids=e.s['test'];tt=time.perf_counter();state=e.state(ids,empty(ids),4);cold=time.perf_counter()-tt
 tt=time.perf_counter()
 for _ in range(20):e.predict(ids,empty(ids))
 cache=(time.perf_counter()-tt)/20
 predict(w,state.x);tt=time.perf_counter()
 for _ in range(20):predict(w,state.x)
 gpu=(time.perf_counter()-tt)/20
 t=build(e,w,ids,4,fan=3);a=methods(estimates4(pack,t),rad)
 # Output-only prefix stress. Forcefully replace hidden evidence in the visible-input test.
 first=t.levels[0];c=e.c;old=c.evidence[ids].copy();e.cache={}
 c.evidence[ids]=np.where(first.m[:,:,None],old,999)
 probe=e.state(ids,first.m,4)
 assert np.array_equal(probe.x,first.x[:,:64])
 c.evidence[ids]=old;e.cache={}
 # Common stop candidate from the original M5 one-step rule
 m5=[]
 for h in t.levels:
  v=predict(w,h.x[:,:64])[0]
  m5.append(np.where(c.available[h.i]&~h.m,v,-np.inf).max(1)<=0)
 stop=np.concatenate(m5)
 scores={k:binary(a[k]) for k in ['P0','P1','P2','P3','P4','P5','P6','A1','A2','A3','abs','rank','wm','focus','boot','robust','Bound']}
 # Step-conditional residual gate calibrated on the independent discover split
 de=build(e,w,e.s['discover'],4,fan=3)
 scores['surpriseQ']=scores['P0'].copy()
 scores['surpriseQ'][:,1]=np.concatenate([h.surprise>np.median(dev.surprise) for h,dev in zip(t.levels,de.levels)])
 # Restrict inference to common KEEP/REPLAN menus, STOP eligibility identical across policies
 score(t,y);r=[];diag=[]
 for strict in [True,False]:
  for key,s in scores.items():
   v=s.copy();v[:,-1]=np.where(stop,1e5,-1e5)
   df,_,sch=run(t,v,strict)
   r.append(df.assign(method=key,strict=strict))
   if strict and key=='A2':
    rng=np.random.default_rng(k)
    for j in range(20):
     for name,schedule in [('Rate',rng.permutation(sch.ravel()).reshape(sch.shape)),('Timing',rng.permutation(sch))]:
      assert schedule.sum()==sch.sum()
      d=run(t,v,True,schedule=schedule)[0]
      r.append(d.assign(method=name+str(j),strict=True))
   if strict and key in ['A2','P1','P0']:
    # actual endpoint under perfect decision (offline-only) excluded from fitting
    for h,z in zip(t.levels,pieces(t,v)):
     target=h.D[:,1];est=z[:,1];keep=est<=0
     diag.append(dict(method=key,depth=h.depth,optimal_keep=keep[target<=0].mean(),useful=(~keep[target>0]).mean(),error=abs(est-target).mean(),corr=np.corrcoef(abs(est-target),np.where(keep,target.clip(0),(-target).clip(0)))[0,1]))
  # restricted perfect-feedback comparator
  best=None;lst=[]
  for h in t.levels[::-1]:
   z=h.U.copy()
   if best is not None:z[:,:3]=best.reshape(-1,3)
   z[:,2]=-1e6
   if strict:z[:,3]=-1e6
   best=z.max(1);lst.append(z)
  r.append(run(t,np.vstack(lst[::-1]),strict)[0].assign(method='Oracle',strict=strict))
 df=pd.concat(r)
 df['method']=df.method.str.replace(r'^(Rate|Timing)\d+$',r'\1',regex=True)
 df.groupby(['idx','strict','method'],as_index=False).mean(numeric_only=True).assign(center=site,seed=k).to_parquet(f/'binary.parquet')
 pd.DataFrame(diag).assign(seed=k,center=site,cold_ms=cold*1000,cache_ms=cache*1000,planner_ms=gpu*1000,n=len(ids)).to_csv(f/'binary.csv',index=False)
if __name__=='__main__':
 for j,(s,k) in enumerate((s,k) for s in sites for k in cfg['seeds']):
  if j%2!=int(sys.argv[1]):continue
  f=D/'private'/f'main_{s}_{k}_4'
  while not (f/'DONE').exists():time.sleep(5)
  if not (f/'binary.csv').exists():process(s,k)
  print(j,flush=True)
