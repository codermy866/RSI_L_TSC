from decision_v3.rsi import *
from decision_v3.models import unpack
import time
D=Path('results/v4')
def setup(site,seed,B):
 c,s,d=load(site,seed);y=c.labels.copy();c.labels=np.full(len(y),-1,int)
 e=Replay.__new__(Replay);e.c=c;e.s=s;e.seed=seed;e.kind='R1';e.cache={};e.fixed=np.array(json.loads((d/'fit.json').read_text())['order'])
 f=next(priv.glob(f'{site}_{seed}_R1_B{B}_*'))
 e.groups,mods0=joblib.load(f/'oof.joblib');e.models=mods0+[joblib.load(d/'R1_1.joblib')]
 model=torch.load(f/'M5.pt',map_location='cuda',weights_only=False);model.net.eval()
 e.th=json.loads((f/'FROZEN.json').read_text())['threshold']
 return e,model,y
def mask(p):return np.eye(20,dtype=bool)[p].any(1)
@torch.no_grad()
def predict(model,x):
 a=tensor(x);v=model.scores(a);q=model.q(a)[:,None];mu,sd,*_=unpack(model.raw(a))
 return v.cpu().numpy(),((1-q)*mu[:,:,0]+q*mu[:,:,1]).cpu().numpy(),sd.mean(2).cpu().numpy()
def top(v,legal,L):
 return np.argsort(-np.where(legal,v,-np.inf),axis=1,kind='stable')[:,:L]
def visual(t,c,scan,kind):
 m=t.m[:,8:];n=m.sum(1)[:,None].clip(1)
 r,a=np.nonzero(m)
 ev=c.evidence[t.i,2:]*t.m[:,2:,None]
 out={'S0':np.empty((len(m),0)),'S1':np.c_[t.p*(1-t.p)],'S2':np.zeros((len(m),1))}
 if scan is None:return out
 h=scan[t.i[r],a]
 def pool(v):
  z=np.zeros((len(m),v.shape[1]));np.add.at(z,r,v);return z/n
 out['S2']=pool(h[:,:,64].mean(1,keepdims=True))
 h=h[:,:,:64];h/=np.linalg.norm(h,axis=2,keepdims=True).clip(1e-6)
 col=ev[:,:6].sum(1)/t.m[:,2:8].sum(1)[:,None].clip(1)
 for k in [16,32,64]:out['S3_'+str(k)]=np.c_[col[:,:k],pool(h[:,4,:k])]
 octv=pool(h[:,4,:32]);out['S4']=np.c_[out['S3_32'],(col*octv).sum(1)]
 ang=a*np.pi/6
 out['S5']=np.c_[out['S4'],pool(h[:,4,:16]*np.cos(ang[:,None])),pool(h[:,4,:16]*np.sin(ang[:,None]))]
 out['mean']=np.c_[col,pool(h.mean(1))]
 out['var']=np.c_[out['mean'],pool(h.var(1))]
 out['scan']=np.c_[out['var'],pool(h[:,5:].mean(1)-h[:,:5].mean(1))]
 return out
def build(e,model,ids,B,scan=None,condition='clean',fan=2):
 rng=np.random.default_rng(e.seed+71);c=e.c
 i=ids.copy();m=empty(i);root=e.state(i,m,B)
 v,mu,sd=predict(model,root.x);p=top(v,root.legal,B)
 if condition=='static':p=top(-np.argsort(np.tile(e.fixed,(len(i),1))),root.legal,B)
 cost=np.full(20,.025)
 if condition=='hetero':cost=np.array([.005,.01]+[.035]*6+[.05]*12)
 if condition=='missing':
  allowed=c.available[i].copy();allowed[:,2:8]=False;p=top(v,allowed,B)
 else:allowed=c.available[i].copy()
 original=p.copy();row=np.arange(len(i));first=p[:,0]
 m[row,first]=True
 expected=mu[row,first];old=root.z;oldsd=sd[row,first]
 p=p[:,1:];levels=[]
 for depth in range(1,B):
  n=len(i);row=np.arange(n);t=e.state(i,m,B);x=t.x.copy();legal=allowed&~m
  x[:,2:22]=allowed
  if condition in ['zero','constant','shuffle']:
   x[:,42:62]=0;x[:,-1]=logit(e.predict(i,empty(i))) if condition!='constant' else 0
   if condition=='shuffle':
    perm=rng.permutation(n);x[:,-1]=t.z[perm]
  if condition.startswith('noise'):x[:,-1]+=rng.normal(size=n)*float(condition[5:])
  val,mu,sd=predict(model,x)
  if condition.startswith('error'):val+=rng.normal(size=val.shape)*float(condition[5:])
  L=B-depth
  q=top(val,legal,L)
  if condition=='zero':q=p.copy()
  if condition=='bundle' and L>1:
   same=mods[None,:20]==mods[q[:,0],None]
   q=top(val+same*1e3,legal,L)
  plans=[p,q]
  if fan==3:plans.append(top(val,legal,L+1)[:,1:])
  nxt=np.stack(plans,1);active=nxt[:,:,0]
  assert np.take_along_axis(legal,nxt.reshape(n,-1),1).all()
  # Only visible quantities enter the decision function.
  dz=x[:,-1]-old;surprise=abs(dz-expected)/oldsd.clip(.035)
  entropy=lambda z:np.logaddexp(0,z)-expit(z)*z
  de=abs(entropy(x[:,-1])-entropy(old))
  flags=np.stack([mask(a) for a in plans],1)
  wm=(flags*(val[:,None]+.025-cost)).sum(2)
  wm=np.c_[wm,np.zeros(n)];wm-=wm[:,:1]
  inp=np.c_[x,flags[:,0],flags[:,1],np.eye(20)[p[:,0]],np.eye(20)[q[:,0]],dz,de,surprise]
  if condition=='missing':inp[:,2:22]=allowed
  h=NS(i=i,m=m,p=p,q=q,plans=nxt,flags=flags,x=inp,wm=wm,depth=depth,fan=fan,
       risk=abs(expit(x[:,-1])-expit(old)),entropy=de,surprise=surprise,z=t.z,
       spent=m@cost,visible=visual(t,c,scan,condition) if scan is not None else {},change=(p!=q).any(1),
       coin=rng.random(n),response=t.z-old,expected=expected)
  levels.append(h)
  # Independent scorer evaluates precommitted tails. No labels or returned tail values enter inp.
  h.probs=np.column_stack([e.predict(i,m|a) for a in flags.transpose(1,0,2)]+[t.p])
  h.costs=np.c_[np.stack([(m|a)@cost for a in flags.transpose(1,0,2)],1),h.spent]
  if L==1:break
  acc=active.reshape(-1);expected=mu[row[:,None],active].reshape(-1);oldsd=sd[row[:,None],active].reshape(-1)
  old=np.repeat(x[:,-1],fan);allowed=np.repeat(allowed,fan,0)
  i=np.repeat(i,fan);m=np.repeat(m,fan,0);m[np.arange(len(i)),acc]=True;p=nxt[:,:,1:].reshape(-1,L-1)
 return NS(levels=levels,ids=ids,B=B,original=original,first=first,fan=fan,cost=cost,
           init=e.predict(ids,mask(original)),centers=c.centers[ids],th=e.th)
def score(tree,y):
 for h in tree.levels:
  h.U=-probability_loss(y[h.i,None],h.probs,2)-h.costs
  h.D=h.U-h.U[:,:1]
 tree.y=y[tree.ids]
 return tree
