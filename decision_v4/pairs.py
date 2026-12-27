from .tree import *
import sys
def paired(site,seed,smoke=False):
 e,model,y=setup(site,seed,4);ids=e.s['discover' if smoke else 'test']
 out=[]
 class Locked:
  paired=True
  def __init__(self,base,force):self.base=base;self.force=force
  def __call__(self,t):
   val=plan(self.base,t,False,self.force)
   # Keep first decision identical to fixed, then reveal and re-score.
   if hasattr(t,'commit'):del t.commit
   return val
 for force in [False,True]:
  a,b=[simulate(e,ids,4,p,force) for p in (Two(model,False,force,True),Locked(model,force))]
  assert np.array_equal(a.acts[:,0],b.acts[:,0])
  if not smoke:
   f=next(priv.glob(f'{site}_{seed}_R1_B4_*'))
   ref=np.load(f/('M6_fixed_'+('strict' if force else 'stop')+'_0_A_deployed.npz'))
   assert np.array_equal(ref['actions'],a.acts)
  u=lambda r:-probability_loss(y[ids],r.p,2)-.025*r.calls
  out.append(pd.DataFrame(dict(idx=ids,center=site,seed=seed,strict=force,y=y[ids],fixed=u(a),locked=u(b),delta=u(b)-u(a),dc=b.calls-a.calls,second=(a.acts[:,1]!=b.acts[:,1]))))
 return pd.concat(out)
if __name__=='__main__':
 g=int(sys.argv[1])
 if g==0:
  print(paired('enshi',17,True).delta.mean(),flush=True)
  e,w,y=setup('enshi',17,4);t=score(build(e,w,e.s['discover'],4,fan=3),y);print(t.levels[0].D.mean(),flush=True)
 for j,(site,seed) in enumerate((s,k) for s in sites for k in cfg['seeds']):
  f=D/'private'/f'pair{j}.parquet'
  if j%2==g and not f.exists():
   paired(site,seed).to_parquet(f);print(j,flush=True)
