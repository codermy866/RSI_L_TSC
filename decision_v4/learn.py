from .tree import *
def features(h,key):
 if key=='mask':return h.x[:,2:42]
 if key=='NoWM':return h.x[:,:64]
 if key=='S0':return h.x
 return np.c_[h.x,h.visible[key]]
def arrays(t,key):
 return np.concatenate([features(h,key) for h in t.levels])
def targets(t):return np.concatenate([h.U for h in t.levels])
def diff(u):return u-u[:,:1]
def learn(t,seed,key='S0',loss='pair',sample=None,labels=None):
 torch.manual_seed(seed);X=arrays(t,key);u=targets(t) if labels is None else labels
 Y=u if loss=='abs' else diff(u)
 mean=X.mean(0);sd=X.std(0).clip(.05)
 x=tensor(((X-mean)/sd).clip(-6,6));y=tensor(Y)
 ids=np.concatenate([h.i for h in t.levels]);w=np.concatenate([np.full(len(h.i),len(t.ids)/len(h.i)) for h in t.levels])
 if sample is not None:w*=sample[ids]
 w=tensor(w/w.mean())[:,None]
 net=nn.Sequential(nn.Linear(x.size(1),48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,y.size(1))).cuda()
 opt=torch.optim.AdamW(net.parameters(),lr=.006)
 for _ in range(36):
  a=net(x)
  if loss in ['rank','focus']:
   obj=F.softplus(-a*y.sign())*y.abs()
   if loss=='focus':obj=obj+(a-y).square()
  else:obj=(a-y).square()
  val=(obj*w).mean();opt.zero_grad();val.backward();opt.step()
 assert torch.isfinite(val)
 return net,mean,sd,key,loss
@torch.no_grad()
def apply(pack,t):
 net,mean,sd,key,loss=pack
 a=net(tensor(((arrays(t,key)-mean)/sd).clip(-6,6))).cpu().numpy()
 if loss=='abs':return diff(a)
 a[:,0]=0
 return a
def fit(t,seed,centers,extra=False):
 p={k:learn(t,seed,loss=k) for k in ['pair','abs','rank','focus']}
 rng=np.random.default_rng(seed)
 for k in range(4):
  p['deep'+str(k)]=learn(t,seed+k+1)
  p['boot'+str(k)]=learn(t,seed,sample=np.bincount(rng.choice(t.ids,len(t.ids)),minlength=935))
 for j,c in enumerate(np.unique(t.centers)):p['site'+str(j)]=learn(t,seed,sample=(centers!=c))
 if extra:
  for k in ['mask','NoWM',*t.levels[0].visible]:
   if k!='S0':p[k]=learn(t,seed,k)
 return p
def estimates4(pack,t):
 a={k:apply(v,t) for k,v in pack.items()}
 for tag in ['deep','boot','site']:
  g=np.array([a.pop(tag+str(i)) for i in range(4)])
  a[tag]=a['pair']-.5*g.std(0)
  if tag=='site':a['robust']=g.min(0)
  if tag=='deep':a['sd']=g.std(0)
 a['wm']=np.vstack([h.wm for h in t.levels])
 a['P0']=np.zeros_like(a['pair'])
 for k,f in [('P1',lambda h:np.ones(len(h.i))),('P2',lambda h:h.coin<.5),('P3',lambda h:np.full(len(h.i),h.depth%2==0)),('P4',lambda h:h.risk>.05),('P5',lambda h:h.entropy>.05),('P6',lambda h:h.surprise>1)]:
  a[k]=np.zeros_like(a['pair']);a[k][:,1]=np.concatenate([f(h) for h in t.levels])
 return a
def calibrate(a,t):
 # One simultaneous one-sided prediction band per independent patient.
 v=a['pair']-diff(targets(t));ix=np.concatenate([h.i for h in t.levels])
 r=np.array([v[ix==j].max() for j in t.ids]);k=int(np.ceil(.9*(len(r)+1)))
 return np.sort(r)[k-1] if k<=len(r) else 1e3
def methods(a,rad):
 a['A1']=a['pair'];a['A2']=a['deep']
 a['A3']=a['pair']-rad;a['A3'][:,0]=0
 a['Bound']=a['robust']-rad;a['Bound'][:,0]=0
 return a
def pieces(t,x):return np.split(x,np.cumsum([len(h.i) for h in t.levels[:-1]]))
def oracle(t,strict):
 best=None;out=[]
 for h in reversed(t.levels):
  u=h.U.copy()
  if best is not None:u[:,:-1]=best.reshape(-1,t.fan)
  if strict:u[:,-1]=-np.inf
  best=u.max(1);out.append(u)
 return np.vstack(out[::-1])
def run(t,sc,strict=True,price=0,events=False,schedule=None):
 n=len(t.ids);b=np.arange(n);alive=np.ones(n,bool);p=t.init.copy();calls=np.full(n,t.B);cost=t.cost[t.original].sum(1)
 counts=np.zeros((n,10));log=[];sched=np.zeros((n,t.B-1),int)
 for j,(h,a) in enumerate(zip(t.levels,pieces(t,sc) if t.levels else [])):
  ix=np.flatnonzero(alive);r=b[ix]
  s=a[r].copy();s[:,1:-1]-=price
  if strict:s[:,-1]=-np.inf
  act=s.argmax(1) if schedule is None else schedule[ix,j]
  sched[ix,j]=act
  stop=act==t.fan;edited=(act>0)&~stop;change=edited&(h.plans[r,act.clip(max=t.fan-1)]!=h.p[r]).any(1)
  u=h.U[r];d=u[np.arange(len(r)),act]-u[:,0]
  gain=(u[:,1:-1]-u[:,:1]).max(1).clip(0)
  over=edited*(-d).clip(0);under=(act==0)*gain
  counts[ix]+=np.stack([np.ones(len(ix)),edited,change,edited&(d>1e-9),edited&(d< -1e-9),under>1e-9,over,under,edited*d,stop],1)
  p[ix]=h.probs[r,act];cost[ix]=h.costs[r,act];calls[ix[stop]]=j+1
  if events:
   log.append(pd.DataFrame(dict(idx=h.i[r],depth=j+1,observed=h.m[r]@bits,returned=h.response[r],error=abs(h.response[r]-h.expected[r]),original=list(t.original[ix]),remaining=list(h.p[r]),proposal=list(h.q[r]),chosen=list(h.plans[r,act.clip(max=t.fan-1)]),action=act,change=change,keep=u[:,0],switch=u[:,1],stop=u[:,-1],delta=u[:,1]-u[:,0],actual=d,harmful=edited&(d<0),missed=under>0,left=t.B-j-1,cost=h.spent[r],identified=True)))
  alive[ix[stop]]=False;b[ix]=r*t.fan+act.clip(max=t.fan-1)
 loss=probability_loss(t.y,p,2);u=-loss-cost-price*counts[:,1]
 assert np.isfinite(u).all() and np.all(calls<=t.B)
 if strict:assert (calls==t.B).all()
 df=pd.DataFrame(counts,columns='opps replan change good bad missed over under gain stop'.split()).assign(idx=t.ids,y=t.y,p=p,loss=loss,cost=cost,planning=price*counts[:,1],calls=calls,utility=u,pred=p>=t.th)
 return df,log,sched
