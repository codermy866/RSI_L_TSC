"""Remove every returned value and every response-dependent proposal.
This is a controlled stress experiment, not a deployable policy."""
from .evolve import *
import sys
def one(site,k):
 f=D/'private'/f'main_{site}_{k}_4'
 e,w,y=setup(site,k,4);ids=e.s['test']
 packs,rad,_,_=torch.load(f/'frozen.pt',weights_only=False,map_location='cuda')
 # Generate legal proposals without using row-specific responses. Risk readout for scoring stays real.
 cache=e.predict
 initial=cache(ids,empty(ids))
 mu=dict(zip(ids,initial))
 e.predict=lambda i,m:np.array([mu[j] for j in i])
 t=build(e,w,ids,4,fan=3,condition='constant')
 e.predict=cache
 a=methods(estimates4(packs,t),rad)
 # A matched baseline must use the identical original plan.
 t.init=cache(ids,mask(t.original))
 for h in t.levels:
  h.probs=np.column_stack([cache(h.i,h.m|x) for x in h.flags.transpose(1,0,2)]+[cache(h.i,h.m)])
 score(t,y)
 rows=[]
 for st in [True,False]:
  for name in ['A1','A2','A3','P0','P1']:
   df=run(t,a[name],st)[0]
   rows.append(dict(strict=st,method=name,seed=k,center=site,replan=df.replan.mean(),change=df.change.mean(),utility=df.utility.mean(),calls=df.calls.mean()))
 pd.DataFrame(rows).to_csv(f/'null.csv',index=False)
if __name__=='__main__':
 for j,(s,k) in enumerate((s,k) for s in sites for k in cfg['seeds']):
  if j%2==int(sys.argv[1]) and not (D/'private'/f'main_{s}_{k}_4/null.csv').exists():one(s,k)
