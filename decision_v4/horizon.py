"""Exploratory 2x2 counterfactual replay after discovering opposite signs."""
from .learn import *
import sys
@torch.no_grad()
def follow(e,w,ids,first_rule,tail_rule,adaptive,period=2):
 m=empty(ids);row=np.arange(len(ids));seq=[]
 for j in range(4):
  t=e.state(ids,m.copy(),4)
  if j%period==0:
   val=w(t);order=top(val,t.legal,period)
   if first_rule=='look' or tail_rule=='look':
    look=plan(w,t,False,True)
    if first_rule=='look':order[:,0]=pick(t,look,True)
    remain=t.legal.copy();remain[row,order[:,0]]=False
    order[:,1]=t.commit[row,order[:,0]] if tail_rule=='look' else top(val,remain,1)[:,0]
   act=order[:,0]
  elif adaptive:act=pick(t,w(t),True)
  else:act=order[:,j%period]
  assert t.legal[row,act].all()
  seq.append(act);m[row,act]=True
 return e.predict(ids,m),np.stack(seq,1)
@torch.no_grad()
def rollout(w,h,draws=16):
 # Marginalize latent pathology using visible q; common random numbers across suffixes.
 x=tensor(h.x[:,:64]);q=w.q(x);z=x[:,-1];n=len(z)
 eps=torch.quasirandom.SobolEngine(6,scramble=True,seed=101).draw(draws).cuda()
 eps=torch.special.ndtri(eps.clamp(.0001,.9999))
 cat=torch.arange(2,device='cuda')[None,:,None].expand(n,2,draws).reshape(-1)
 idx=torch.arange(len(cat),device='cuda');out=[]
 for p in h.plans.transpose(1,0,2):
  a=x.repeat_interleave(2*draws,0)
  for j,acts in enumerate(p.T):
   act=torch.tensor(acts.copy(),device='cuda').repeat_interleave(2*draws)
   mu,sd,b,v,r=[k[idx,act,cat] for k in unpack(w.raw(a))]
   u=eps[:,2*j].repeat(n*2);l=eps[:,2*j+1].repeat(n*2)
   a[idx,22+act]=1;a[idx,42+act]=b+v*(r*u+(1-r.square()).sqrt()*l)
   a[:,-2]-=.25;a[:,-1]+=mu+sd*u
  end=a[:,-1].reshape(n,2,draws)
  out.append((1-q)*(F.softplus(z)-F.softplus(end[:,0]).mean(1))+2*q*(F.softplus(-z)-F.softplus(-end[:,1]).mean(1))-.025*p.shape[1])
 out=torch.stack(out+[torch.zeros_like(q)],1)
 return (out-out[:,:1]).cpu().numpy()
def process(site,k):
 e,w,y=setup(site,k,4);ids=e.s['test'];rows=[]
 for first,tail,period in [('rank','rank',4),('rank','rank',2),('rank','look',2),('look','rank',2),('look','look',2)]:
  a,b=[follow(e,w,ids,first,tail,ad,period) for ad in [False,True]]
  assert np.array_equal(a[1][:,0],b[1][:,0])
  u=lambda p:-probability_loss(y[ids],p,2)-.1
  rows.append(pd.DataFrame(dict(idx=ids,center=site,seed=k,y=y[ids],first=first,tail=tail,period=period,fixed=u(a[0]),adaptive=u(b[0]),effect=u(b[0])-u(a[0]),changed=(a[1]!=b[1]).any(1))))
 f=D/'private'/f'main_{site}_{k}_4'
 t=build(e,w,ids,4,fan=3);v=np.vstack([rollout(w,h) for h in t.levels])
 score(t,y)
 df=pd.concat([run(t,v,s)[0].assign(strict=s,seed=k,center=site) for s in [True,False]])
 df.to_parquet(f/'rollout.parquet');pd.concat(rows).to_parquet(f/'horizon.parquet')
if __name__=='__main__':
 for j,(s,k) in enumerate((s,k) for s in sites for k in cfg['seeds']):
  if j%2==int(sys.argv[1]) and not (D/'private'/f'main_{s}_{k}_4/horizon.parquet').exists():
   process(s,k);print(j,flush=True)
