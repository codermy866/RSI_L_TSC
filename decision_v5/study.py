"""One-revision experiments. Choice never receives counterfactual outputs."""
from decision_v4.tree import *
import sys,itertools
from sklearn.model_selection import KFold
from scipy.stats import rankdata
root=Path(os.environ['R5'])
spec=json.load(open('configs/v5/protocol.json'))
def menu(e,w,i,B,d,kind):
 init=e.state(i,empty(i),B)
 n=len(i);r=np.arange(n)
 order=e.fixed if kind=='fixed' else np.r_[8:20,0:8]
 val=w(init) if kind=='rank' else -np.argsort(np.tile(order,(n,1))).astype(float)
 ranked=top(val,init.legal,15)
 prefix=ranked[:,:d]
 # Same legal ordered menu, constructed before any feedback.
 free=init.legal&~mask(prefix)
 tails=[ranked[:,d:B]]
 for priority in [np.r_[8:20,0:8],np.r_[14:20,8:14,0:8],np.r_[0:2,19:7:-1,2:8]]:
  tails.append(top(-np.argsort(np.tile(priority,(n,1))).astype(float),free,B-d))
 # Remove identical sets (rank ties, OCT-first menus).
 seen=np.zeros((n,0),int)
 for j,p in enumerate(tails):
  for shift in range(16):
   code=mask(p)@bits;dup=(seen==code[:,None]).any(1)
   if not dup.any() or B==d:break
   p[dup]=np.roll(ranked[dup,d:],-shift-1,axis=1)[:,:B-d]
  if d<B:assert not dup.any()
  seen=np.c_[seen,code]
 tails=np.stack(tails,1)
 plans=np.concatenate([np.repeat(prefix[:,None],4,axis=1),tails],2)
 assert (np.eye(20,dtype=bool)[plans].any(2).sum(2)==B).all() and np.take_along_axis(init.legal,plans.reshape(n,-1),1).all()
 return init,prefix,plans
def visible(e,i,init,prefix,plans,B):
 m=mask(prefix);s=e.state(i,m,B)
 obs=np.where(m[:,:,None],e.c.evidence[i],0)
 row=np.arange(len(i))[:,None]
 z=np.c_[s.z-init.z,s.x[:,42:62][row,prefix]]
 # Plan identities, initial risk and availability remain visible in every arm.
 x=np.c_[init.x[:,:22],init.z,m,np.eye(20,dtype=bool)[plans].any(2).reshape(len(i),-1)]
 return x,np.c_[z,obs[row,prefix].reshape(len(i),-1)]
def build5(e,w,i,B,d,kind):
 init,prefix,plans=menu(e,w,i,B,d,kind)
 x,f=visible(e,i,init,prefix,plans,B)
 return NS(i=i,x=x,f=f,prefix=prefix,plans=plans,B=B,d=d,c=e.c.centers[i])
def label(t,e,y):
 t.y=y[t.i]
 t.p=np.column_stack([e.predict(t.i,mask(p)) for p in t.plans.transpose(1,0,2)])
 t.u=-probability_loss(t.y[:,None],t.p,2)-.025*t.B
 t.target=t.u[:,1:]-t.u[:,:1]
def permute(t,seed):
 # Cyclic, fixed-point-free permutations within exact matching strata.
 groups={};idx=np.arange(len(t.i));p=np.tile(idx,(spec['permutations'],1))
 for j in idx:
  k=(t.c[j],tuple(t.prefix[j]),tuple(t.x[j,2:22]),int(t.x[j,1]),int(np.floor(t.x[j,0]*2)))
  groups.setdefault(k,[]).append(j)
 rng=np.random.default_rng(seed)
 for g in groups.values():
  if len(g)>1:
   for row in p:
    a=rng.permutation(g);row[a]=np.roll(a,rng.integers(1,len(a)))
 return p,p[0]!=idx
def fit(x,f,y,seed,kind):
 torch.manual_seed(seed)
 x0=x.mean(0);xs=x.std(0).clip(.15);f0=f.mean(0);fs=f.std(0).clip(.05)
 a=tensor(((x-x0)/xs).clip(-5,5));r=tensor(((f-f0)/fs).clip(-5,5));b=tensor(y)
 nets=[]
 for j in range(spec['ensemble']):
  net=nn.Sequential(nn.Linear(a.shape[1]+r.shape[1]+1,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,3)).cuda()
  opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.02)
  for epoch in range(spec['epochs']):
   flag=torch.rand((len(a),1),device='cuda')
   flag=(flag>=spec['drop_feedback']).float() if kind=='joint' else torch.full_like(flag,float(kind!='blind'))
   pred=net(torch.cat([a,r*flag,flag],1))
   loss=F.smooth_l1_loss(pred,b,beta=.25)
   opt.zero_grad();loss.backward();opt.step()
  assert torch.isfinite(loss)
  nets.append(net.eval())
 return nets,x0,xs,f0,fs
@torch.no_grad()
def estimate(pack,x,f,show=True):
 nets,x0,xs,f0,fs=pack
 a=np.c_[((x-x0)/xs).clip(-5,5),((f-f0)/fs).clip(-5,5)*show,np.full(len(x),show)]
 a=tensor(a)
 return torch.stack([net(a) for net in nets]).mean(0).cpu().numpy()
def train(t,seed):
 packs={k:fit(t.x,t.f,t.target,seed,k) for k in ['blind','joint','full']}
 oof=np.zeros_like(t.target)
 for j,(a,b) in enumerate(KFold(3,shuffle=True,random_state=seed).split(t.i)):
  net=fit(t.x[a],t.f[a],t.target[a],seed+j+43,'blind')
  oof[b]=estimate(net,t.x[b],t.f[b],False)
 packs['residual']=fit(t.x,t.f,t.target-oof,seed+77,'full')
 packs['risk']=fit(t.x,t.f[:,:t.d+1],t.target,seed,'full')
 return packs
def choose(v):return np.c_[np.zeros(len(v)),v].argmax(1)
def scores5(t,packs):
 blind=estimate(packs['blind'],t.x,t.f,False)
 inc=estimate(packs['residual'],t.x,t.f)
 return blind,inc
def gate(pack,e,y,kind,B,d,wmap):
 def deltas(role):
  t=build5(e,wmap, e.s[role],B,d,kind)
  b,r=scores5(t,pack);a=np.array([choose(b+l*r) for l in [0,*spec['gate_scales']]])
  label(t,e,y);u=t.u[np.arange(len(t.i)),a]
  return t,u[1:]-u[0]
 t,delta=deltas('verify')
 s=np.array([delta[:,t.c==c].mean(1) for c in np.unique(t.c)])
 ok=(s.min(0)>=-spec['gate_max_decline'])&(s.mean(0)>0)
 j=np.argmax(np.where(ok,s.mean(0),-np.inf));l=spec['gate_scales'][j] if ok.any() else 0
 lo=None
 if l:
  co,dlt=deltas('confirm');lo=float(confirm(e,co.i,dlt[j]))
 return dict(selected=l,final=l if l and lo>0 else 0,lower=lo,verify=s.mean(0).tolist(),worst=s.min(0).tolist())
def policies(t,packs,g,seed):
 b,r=scores5(t,packs);j=packs['joint'];hidden=estimate(j,t.x,t.f,False)
 perm,eligible=permute(t,seed+37)
 act=dict(keep=np.zeros(len(b),int),blind=choose(b),hidden=choose(hidden),joint=choose(estimate(j,t.x,t.f)),full=choose(estimate(packs['full'],t.x,t.f)),risk=choose(estimate(packs['risk'],t.x,t.f[:,:t.d+1])),residual=choose(b+r),guard=choose(b+g['final']*r))
 rr=np.tile(np.arange(len(b)),len(perm))
 act['permuted']=choose(estimate(j,t.x[rr],t.f[perm.ravel()])).reshape(perm.shape)
 act['random']=np.random.default_rng(seed).integers(4,size=perm.shape)
 return act,eligible
def execute(site,seed,smoke=False):
 e,wmap,y=setup(site,seed,4)
 assert (e.c.labels==-1).all()
 for kind,B,d in (spec['settings'][:1] if smoke else spec['settings']):
  tag=f'{site}_{seed}_{kind}_{B}_{d}' if not smoke else 'smoke'
  f=root/'private'/tag;f.mkdir(exist_ok=True)
  if (f/'DONE').exists():continue
  tick=time.time()
  if kind=='rank':e,wmap,y=setup(site,seed,B)
  tr=build5(e,wmap,e.s['train'],B,d,kind);label(tr,e,y)
  if d<B:
   packs=train(tr,seed);g=gate(packs,e,y,kind,B,d,wmap)
   torch.save(packs,f/'model.pt')
  else:g=dict(final=0,selected=0,lower=None)
  (f/'frozen.json').write_text(json.dumps(g))
  ids=e.s['discover' if smoke else 'test']
  t=build5(e,wmap,ids,B,d,kind)
  if d<B:
   a,eligible=policies(t,packs,g,seed)
   # Unavailable-to-controller observations and all labels changed before a second choice.
   old=e.c.evidence[ids].copy();e.cache={}
   try:
    e.c.evidence[ids]=np.where(mask(t.prefix)[:,:,None],old,99.)
    e.c.labels[ids]=1-y[ids]
    tt=build5(e,wmap,ids,B,d,kind);aa,_=policies(tt,packs,g,seed)
    assert np.array_equal(t.f,tt.f) and np.array_equal(t.plans,tt.plans)
    assert all(np.array_equal(a[k],aa[k]) for k in a)
   finally:e.c.labels[ids]=-1;e.c.evidence[ids]=old;e.cache={}
  else:
   a={k:np.zeros(len(ids),int) for k in 'keep blind hidden joint full risk residual guard permuted random'.split()};eligible=np.zeros(len(ids),bool)
  label(t,e,y)
  a['oracle']=t.u.argmax(1)
  records=[]
  for key,v in a.items():
   v=np.atleast_2d(v);idx=np.arange(len(ids))
   pred=t.p[idx,v];u=t.u[idx,v]
   records.append(pd.DataFrame(dict(idx=ids,y=t.y,method=key,eligible=eligible,p=pred.mean(0),utility=u.mean(0),switch=(v!=0).mean(0),change=(v!=a['hidden']).mean(0),loss=(-u-.025*B).mean(0),harm=(u<t.u[:,0]-1e-9).mean(0),gain=(u>t.u[:,0]+1e-9).mean(0),regret=t.u.max(1)-u.mean(0),pred=(pred>=e.th).mean(0))))
  df=pd.concat(records);assert np.isfinite(df.utility).all()
  if d==B:assert df.groupby('idx').utility.std().max()<1e-10
  df.to_parquet(f/'eval.parquet',index=False)
  (f/'DONE').write_text(json.dumps(dict(sha=file_sha256(f/'eval.parquet'),seconds=time.time()-tick,peak=torch.cuda.max_memory_allocated(),gpu=os.environ['CUDA_VISIBLE_DEVICES'])))
  print(tag,len(df),flush=True)
if __name__=='__main__':execute(sys.argv[1],int(sys.argv[2]),'smoke' in sys.argv)
