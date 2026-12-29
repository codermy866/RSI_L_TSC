from .replay import *
from .exchange_math import *
from sklearn.linear_model import Ridge
def subset(t,r):
 return NS(**{k:(v if k=='a' else v[r]) for k,v in vars(t).items()})
def given(t):return NS(**{k:getattr(t,k) for k in ['i','k','x','f','m','L','default','p','a','site']})
def outcomes(t):
 return -probability_loss(t.y[:,None],t.after,2)+probability_loss(t.y,t.p,2)[:,None]
def prepare(path):
 with np.load(path) as x:t=NS(**{k:x[k] for k in x.files})
 assert np.array_equal(np.isfinite(t.after),t.L)
 t.u=outcomes(t);return t
def normalize(x):
 return (x.mean(0),x.std(0).clip(.05))
def scaled(x,stats):
 return ((x-stats[0])/stats[1]).clip(-5,5).astype('f')
def trainnet(x,y,t,seed,loss,draw=None):
 torch.manual_seed(seed)
 n,d=x.shape;w=protocol['width']
 net=nn.Sequential(nn.Linear(d,w),nn.SiLU(),nn.Linear(w,y.shape[1])).cuda()
 opt=torch.optim.AdamW(net.parameters(),lr=protocol['lr'])
 a=tensor(x);u=tensor(np.nan_to_num(y));l=tensor(t.L);r=torch.arange(n,device='cuda')
 for step in range(protocol['epochs']):
  q=net(a);err=q-u
  if loss in ('pair','exchange','rank'):
   j,b,c=[p[step] for p in draw]
   def gap(v):
    z=v[r,b]-v[r,c]
    return z if loss=='pair' else z-v[j,b]+v[j,c]
   g=gap(u);v=gap(q);valid=(r!=j).float() if loss!='pair' else torch.ones_like(g)
   lossvec=(g-v).square() if loss=='exchange' else g.abs()*F.softplus(-g.sign()*v)
   obj=(lossvec*valid).sum()/valid.sum().clamp_min(1)
  else:
   z=F.smooth_l1_loss(q,u,reduction='none',beta=.25) if loss=='smooth' else err.square()
   obj=((z*l).sum(1)/l.sum(1)).mean()
  opt.zero_grad();obj.backward();opt.step()
 assert torch.isfinite(obj)
 return net.eval()
@torch.no_grad()
def forward(net,x):return net(tensor(x)).cpu().numpy()
def learn(t,seed):
 st=normalize(t.x);sf=normalize(t.f);x=scaled(t.x,st);f=scaled(t.f,sf)
 xx=np.c_[x,f];xb=np.c_[x,np.zeros_like(f)]
 y=center(t.u,t.L)
 draws=[torch.as_tensor(g,device='cuda') for g in samples(t,seed,protocol['epochs'])]
 pack={'st':st,'sf':sf}
 def fit(k,z,target,loss):pack[k]=trainnet(z,target,t,seed,loss,draws)
 fit('M1',xb,t.u,'mse');fit('Absolute',xx,t.u,'mse');fit('M2',xx,y,'smooth')
 fit('M4',xx,y,'pair');fit('M5',xx,y,'exchange');fit('XRank',xx,y,'rank')
 ids=np.unique(t.i);oof=np.zeros_like(y);ef=np.zeros_like(f)
 for a,b in KFold(3,shuffle=True,random_state=seed).split(ids):
  train=np.isin(t.i,ids[a]);val=~train
  assert not set(t.i[train])&set(t.i[val])
  base=trainnet(xb[train],t.u[train],subset(t,train),seed,'mse')
  oof[val]=forward(base,xb[val])
  ef[val]=Ridge(alpha=10).fit(x[train],f[train]).predict(x[val])
 pack['mu']=Ridge(alpha=10).fit(x,f)
 rem=center(y-oof,t.L)
 fit('M3',xx,rem,'smooth')
 fit('Xonly',xb,rem,'exchange')
 # X-modulated innovation. Pairwise cycles identify contrasts, not a column offset.
 # Adjust the deployed gauge by computing the prediction at zero innovation.
 fit('M6',np.c_[x,f-ef],rem,'exchange')
 return pack
def predict6(p,t):
 x=scaled(t.x,p['st']);f=scaled(t.f,p['sf']);xx=np.c_[x,f];xb=np.c_[x,f*0]
 def pred(k,z):return forward(p[k],z)
 blind=pred('M1',xb);out={'M1':blind}
 for k in ['Absolute','M2','M4']:out[k]=pred(k,xx)
 out['M3']=blind+pred('M3',xx)
 for k in ['M5','XRank','Xonly']:
  raw=pred(k,xb if k=='Xonly' else xx)
  out[k]=blind+center(raw-p['offset'][k],t.L)
 zero=pred('M6',xb)
 out['Masked']=blind.copy()
 out['M6']=blind+center(pred('M6',np.c_[x,f-p['mu'].predict(x)])-zero,t.L)
 return out
def restore(p,t):
 x=scaled(t.x,p['st']);f=scaled(t.f,p['sf'])
 p['offset']={}
 for k in ['M5','XRank','Xonly']:
  raw=forward(p[k],np.c_[x,f if k!='Xonly' else f*0])
  p['offset'][k]=(raw*t.L).sum(0)/t.L.sum(0).clip(1)
 return p
def choose(t,v):return np.where(t.L,v,-np.inf).argmax(1)
def values(t,v):
 r=np.arange(len(t.i));return t.u[r,choose(t,v)]
def avg(t,v):return np.mean([v[t.site==k].mean() for k in np.unique(t.site)])
