from .models import *
from scipy.special import softmax
from scipy.stats import rankdata
from rsi_tsc.replay import CaseReplay,observed_features
from rsi_tsc.solver import fit_values
from sb3_contrib import MaskablePPO

def scores(t,s,force=False):
    if s.shape[1]==20:s=np.c_[s,np.zeros(len(s))]
    assert np.isfinite(s).all()
    return np.where(np.c_[t.legal,np.full(len(s),not force)],s,-np.inf)
def pick(t,s,force=False):
    a=scores(t,s,force)
    return np.where(a[:,-1]>=a[:,:20].max(1),20,a.argmax(1))
def categorical(prob,u):
    assert np.allclose(prob.sum(1),1) and np.all(prob>=0)
    return (np.cumsum(prob,1)>u[:,None]).argmax(1)

def simulate(env,ids,B,policy,force=False,draws=1,seed=193,greedy=False,start=None,rule=None,record=False):
    ids=np.repeat(ids,draws);m=empty(ids) if start is None else start.copy()
    n=len(ids);done=np.zeros(n,bool);history=np.full((n,B),-1,int)
    random=np.random.default_rng(seed).random((B,n));edits={};commit=None;states=[]
    begin=m.sum(1)
    for j in range(B):
        b=np.flatnonzero((~done)&(m.sum(1)<B))
        if not len(b):break
        t=env.state(ids[b],m[b],B)
        if record:states.append((b,t))
        if hasattr(policy,'prob'):
            prob=policy.prob(t)
            a=prob.argmax(1) if greedy else categorical(prob,random[j,b])
        elif getattr(policy,'paired',False) and j%2:
            a=commit[b] if commit is not None else pick(t,policy.base(t),force)
        else:
            val=policy(t);a=pick(t,val,force)
            if hasattr(t,'commit'):
                commit=np.full(n,20,int)
                commit[b]=t.commit[np.arange(len(b)),a.clip(max=19)]
            if rule is not None:
                log=scores(t,val)
                for k,idx in enumerate(b):
                    if idx in edits:continue
                    fake=NS(stop=20,budget=B,calls=j,cohort=env.c)
                    new=rule.choose(fake,log[k],a[k])
                    if new!=a[k]:
                        edits[idx]=(t.obs[k],np.isfinite(log[k]),new,int(a[k]));a[k]=new
        if record:states[-1]+=(a.copy(),)
        history[b,j]=a
        ok=a<20
        assert t.legal[np.arange(len(a))[ok],a[ok]].all()
        if force:assert ok.all()
        m[b[ok],a[ok]]=True;done[b[~ok]]=True
    calls=m.sum(1)
    assert np.array_equal(calls-begin,((history>=0)&(history<20)).sum(1))
    assert np.all(calls<=B)
    return NS(i=ids,p=env.predict(ids,m),calls=calls,acts=history,m=m,stop=done,states=states,edits=edits)
def utility(env,r):
    y=env.c.labels[r.i]
    assert np.isin(y,[0,1]).all()
    return -probability_loss(y,r.p,2)-.025*r.calls

def static(env,name):
    order=list(env.fixed)
    if name=='HPV_First':order=[0]+[a for a in order if a!=0]
    if name in ['Clinical_First','Clinical_Only']:order=[0,1]+[a for a in order if a>1]
    def f(t):
        v=20-np.argsort(env.rand[t.i] if name=='Random' else np.tile(order,(len(t.i),1)),axis=1)
        if name=='Clinical_Only':v[:,2:]=-1
        if name=='Initial':v[:]=-1
        return v.astype(float)
    return f
class Two:
    def __init__(self,base,adaptive,force,paired):
        self.base=base;self.adaptive=adaptive;self.force=force;self.paired=paired
    def __call__(self,t):return plan(self.base,t,self.adaptive,self.force)

class PPOEnv(CaseReplay):
    def __init__(self,env):
        self.source=env
        super().__init__(env.c,None,env.s['train'],4,config)
    def predict(self,patient,seen):return self.source.predict(np.full(len(seen),patient),seen)
def obs(env,t):
    c=env.c
    return np.c_[observed_features(c,t.i,t.m),np.where(t.m[:,:,None],c.evidence[t.i],0).reshape(len(t.i),-1),t.m,c.available[t.i],t.p,(t.B-t.m.sum(1))/t.B].astype('f')

def ppo(env,folder,smoke):
    g=PPOEnv(env)
    model=MaskablePPO('MlpPolicy',g,device='cpu',seed=env.seed,gamma=1.,n_steps=128,batch_size=64,n_epochs=4)
    model.learn(total_timesteps=128 if smoke else 2048);model.save(folder/'ppo')
    one=fit_values(g,env.s['train'],env.seed)
    torch.save(one.state_dict(),folder/'one.pt')
    return model,one

class Policy:
    def __init__(self,env,model,one=None,base=None):
        self.env=env;self.model=model;self.one=one;self.base=base
    @torch.no_grad()
    def __call__(self,t):
        t.obs=obs(self.env,t)
        x=torch.tensor(t.obs)
        # Subtracting a common normalizer does not change ordering.
        logits=self.model.policy.get_distribution(x).distribution.logits.numpy().copy()
        if self.one is not None:logits[:,:20]+=self.one(x).numpy()
        if self.base is not None:logits[:,:20]+=self.base(t)
        return logits

class Dime:
    def __init__(self,env,B,folder):
        self.env=env
        ids,m=random_states(env.c,env.s['train'],B,16,env.seed)
        m[1::16]=False;sel=m.sum(1)<B
        t=env.state(ids[sel],m[sel],B);d,_=env.expand(t)
        y=env.c.labels[t.i,None]
        g=probability_loss(y,t.p[:,None],1)-probability_loss(y,expit(t.z[:,None]+d),1)
        self.scaler=StandardScaler()
        x=torch.tensor(self.scaler.fit_transform(self.features(t)),dtype=torch.float)
        torch.manual_seed(env.seed);self.net=nn.Sequential(nn.Linear(x.shape[1],64),nn.ReLU(),nn.Linear(64,20))
        opt=torch.optim.AdamW(self.net.parameters(),lr=.001)
        rng=np.random.default_rng(env.seed)
        for _ in range(30):
            for b in np.array_split(rng.permutation(len(x)),int(np.ceil(len(x)/128))):
                err=(self.net(x[b])-torch.tensor(g[b],dtype=torch.float))[t.legal[b]]
                opt.zero_grad();err.square().mean().backward();opt.step()
        joblib.dump((self.net,self.scaler),folder/'dime.joblib')
    def features(self,t):return np.c_[observed_features(self.env.c,t.i,t.m),t.p,t.m,self.env.c.available[t.i]]
    def __call__(self,t):return self.net(torch.tensor(self.scaler.transform(self.features(t)),dtype=torch.float)).detach().numpy()-.025

def population(t):
    arr=[]
    for j in range(t.B):
        w=(t.m.sum(1)==j)[:,None]*t.weights[:,None]*t.legal
        arr.append((t.G*w).sum(0)/w.sum(0).clip(1e-8))
    return lambda u:np.array(arr)[u.m.sum(1)]

def rank_audit(t,s):
    v=scores(t,s)[:,:20];g=np.where(t.legal,t.G,-np.inf)
    a=v.argmax(1);best=g.max(1);r=np.arange(len(a))
    def rank(x):return rankdata(np.where(t.legal,x,np.nan),axis=1,nan_policy='omit')
    l,h=rank(v),rank(g)
    def corr(x,y):
        x=np.nan_to_num(x);y=np.nan_to_num(y)
        b=np.sqrt((x*x).sum(1)*(y*y).sum(1))
        return np.divide((x*y).sum(1),b,out=np.full(len(x),np.nan),where=b>0)
    i,j=np.triu_indices(20,1)
    rho=corr(l-np.nanmean(l,1)[:,None],h-np.nanmean(h,1)[:,None])
    tau=corr(np.sign(l[:,i]-l[:,j]),np.sign(h[:,i]-h[:,j]))
    b=pick(t,s);actual=np.c_[g,np.zeros(len(g))][r,b]
    def mean(z):
        ok=np.isfinite(z)
        return np.average(z[ok],weights=t.weights[ok]) if ok.any() else np.nan
    maxmask=v==v.max(1)[:,None]
    return dict(n=len(a),rho=mean(rho),tau=mean(tau),undefined=int(np.isnan(rho).sum()),top1=mean((maxmask&(g==best[:,None])).sum(1)/maxmask.sum(1)),regret=mean(np.maximum(best,0)-actual),**{f'available_{k}':mean(t.legal[:,mods[:-1]==k].any(1)) for k in set(mods[:-1])},**{f'pick_{k}':mean(mods[b]==k) for k in set(mods)})

def probe_mask(ids,budget):
    m=empty(ids)
    if budget>1:m[:,2]=True
    return m
