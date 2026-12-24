from .data import *
from .decision_math import integral
from rsi_tsc.world import Dynamics,nll,entropy
from torch import nn
from torch.nn import functional as F
from copy import deepcopy

def statebank(env,ids,B,current=None):
    allm=[];orig=[]
    for name in ['random','fixed','clinical','current']:
        m=empty(ids)
        if name=='current' and current is None:continue
        for j in range(B):
            allm.append(m.copy());orig.extend([name]*len(ids))
            l=env.c.available[ids]&~m
            if name=='current':q=current(env.state(ids,m,B))
            else:
                o=env.rand[ids] if name=='random' else np.tile(env.fixed if name=='fixed' else np.arange(20),(len(ids),1))
                q=-np.argsort(o,axis=1).astype(float)
            a=np.where(l,q,-np.inf).argmax(1)
            m[np.arange(len(ids)),a]=True
    i=np.tile(ids,len(allm));m=np.vstack(allm)
    u,ix,inv=np.unique((i<<20)+(m@bits),return_index=True,return_inverse=True)
    sources=np.zeros(len(ix),int)
    np.bitwise_or.at(sources,inv,np.array([1<<['random','fixed','clinical','current'].index(x) for x in orig]))
    t=env.targets(env.state(i[ix],m[ix],B))
    t.sources=sources;t.weights=len(ix)/len(ids)/np.bincount(t.i)[t.i]
    return t

def tensor(a):return torch.as_tensor(a,device='cuda',dtype=torch.float32)
def mlp(size,dim):
    return nn.Sequential(nn.Linear(size,64),nn.SiLU(),nn.Dropout(.15),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,dim))
class Q:
    def __init__(self,t,env):
        self.oof=np.zeros(len(t.i))
        def fit(mask):
            return LogisticRegression(C=.1,max_iter=500).fit(t.x[mask],t.y[mask],sample_weight=t.weights[mask])
        for j in range(3):
            test=env.groups[t.i]==j
            self.oof[test]=fit(~test).predict_proba(t.x[test])[:,1]
        self.lr=fit(np.ones(len(t.i),bool))
    def __call__(self,x):
        return (x@torch.as_tensor(self.lr.coef_[0],device=x.device,dtype=x.dtype)+float(self.lr.intercept_[0])).sigmoid()

def unpack(a):
    a=a.reshape(-1,20,2,5)
    return a[...,0],F.softplus(a[...,1])+.035,a[...,2],F.softplus(a[...,3])+.035,.92*a[...,4].tanh()

def distribution_loss(t,d,v,y):
    mu,sd,b,r,rho=t
    u=(d[...,None]-mu)/sd;u2=(v[...,None]-b)/r
    det=1-rho**2
    j=sd.log()+r.log()+.5*det.log()+.5*(u*u+u2*u2-2*rho*u*u2)/det+np.log(2*np.pi)
    return j[:,:,0]*(1-y)+j[:,:,1]*y

class Method:
    def __init__(self,name,size,Qmodel,seed):
        self.name=name;self.Q=Qmodel;self.seed=seed
        torch.manual_seed(seed)
        self.net=(Dynamics(size,20) if name=='M0' else mlp(41 if name=='mask' else size,{'M3':40,'M1':20,'M2':20,'mask':20}.get(name,200))).cuda()
        self.eps=torch.special.ndtri(torch.quasirandom.SobolEngine(2,scramble=True,seed=seed).draw(16).clamp(1e-5,1-1e-5)).cuda()
    def raw(self,x):
        return self.net(torch.cat([x[:,2:42],x[:,-2:-1]],1) if self.name=='mask' else x)
    def q(self,x):return x[:,-1].sigmoid() if self.name=='M4' else self.Q(x)
    def scores(self,x):
        raw=self.raw(x);z=x[:,-1:]
        if self.name in ['mask','M1','M2']:return raw
        if self.name=='M3':return raw[:,:20]-F.softplus(raw[:,20:])-.025
        if self.name=='M0':
            mu,sd,_=raw
            p=(z[:,:,None]+mu[...,0,None]+sd[...,0,None]*self.scale[None,:,None]*self.eps[:,0]).sigmoid()
            return entropy(p.mean(2))-entropy(p).mean(2)-.025
        mu,sd,*_=unpack(raw)
        return integral(z,self.q(x)[:,None],mu,sd)[2]
    @torch.no_grad()
    def __call__(self,t):
        return self.scores(tensor(t.x)).cpu().numpy()
    def fit(self,t,val,epochs,mb=128):
        name=self.name
        def data(a):
            q=self.Q.oof if a is t else self.Q.lr.predict_proba(a.x)[:,1]
            return tuple(tensor(u) for u in (a.x,a.y[:,None],a.legal,a.weights,a.G,a.C,a.K,a.d,a.v,q[:,None]))
        train=data(t);dev=data(val)
        opt=torch.optim.AdamW(self.net.parameters(),lr=.001)
        sg,sc,sk=[max(float(np.mean(a[t.legal]**2)),1e-4) for a in (t.G,t.C,t.K)]
        def loss(x,y,l,w,g,c,k,d,v,q):
            a=self.raw(x);z=x[:,-1:]
            if name in ['M1','mask','M2']:
                e=(a-g)**2/sg
                if name=='M2':
                    delta=g[:,:,None]-g[:,None,:];wt=delta.abs()*l[:,:,None]*l[:,None,:]
                    rank=(F.softplus(-delta.sign()*(a[:,:,None]-a[:,None,:]))*wt).sum((1,2))/wt.sum((1,2)).clamp_min(1e-6)
                    e=e+rank[:,None]
            elif name=='M3':e=(a[:,:20]-c)**2/sc+(F.softplus(a[:,20:])-k)**2/sk
            elif name=='M0':e=nll(torch.stack([d,v],-1),*a)
            else:
                u=unpack(a);e=distribution_loss(u,d,v,y)
                if name=='M5':
                    ch,kh,_=integral(z,q,*u[:2])
                    e=e+(ch-c)**2/sc+(kh-k)**2/sk
            return (((e*l).sum(1)/l.sum(1))*w).sum()
        best=np.inf;hist=[];saved=None
        for epoch in range(epochs):
            self.net.train()
            for b in torch.randperm(len(t.i),device='cuda').split(128):
                opt.zero_grad()
                for j in b.split(mb):
                    (loss(*(v[j] for v in train))/len(b)).backward()
                nn.utils.clip_grad_norm_(self.net.parameters(),1.)
                opt.step()
            self.net.eval()
            with torch.no_grad():err=float(sum(loss(*(v[j:j+mb] for v in dev)) for j in range(0,len(val.i),mb))/len(val.i))
            assert np.isfinite(err)
            hist.append(err)
            if err<best:best=err;saved=deepcopy(self.net.state_dict());at=epoch
            if epoch-at>=12:break
        self.net.load_state_dict(saved)
        if name=='M0':
            with torch.no_grad():
                mu,sd,_=self.raw(dev[0])
                self.scale=((((dev[7]-mu[...,0])/sd[...,0]).square()*dev[2]).sum(0).add(32)/(dev[2].sum(0)+32)).sqrt().clamp(.25,4)
        self.hist=hist
        return self

@torch.no_grad()
def plan(model,t,adaptive=True,force=False):
    if np.all(t.m.sum(1)>=t.B-1):return model(t)
    # Same antithetic Sobol nodes per conditional branch. Neither the class nor the
    # node is part of the successor state. q is recomputed from simulated features.
    x=tensor(t.x);z=x[:,-1:];q=model.q(x)
    u=unpack(model.raw(x))
    commit=torch.full((len(x),20),20,dtype=torch.long,device=x.device)
    first=integral(z,q[:,None],*u[:2])[2]
    r,a=np.nonzero(t.legal&(t.m.sum(1)[:,None]<t.B-1))
    eps=model.eps[:8];h=len(eps)
    for j in range(0,len(r),128):
        row=torch.as_tensor(r[j:j+128],device='cuda');act=torch.as_tensor(a[j:j+128],device='cuda')
        mu,sd,b,v,rho=[k[row,act,:,None] for k in u]
        d=mu+sd*eps[:,0]
        val=b+v*(rho*eps[:,0]+(1-rho.square()).sqrt()*eps[:,1])
        xx=x[row].repeat_interleave(2*h,dim=0);idx=torch.arange(len(xx),device='cuda')
        aa=act.repeat_interleave(2*h)
        xx[idx,22+aa]=1;xx[idx,42+aa]=val.flatten()
        xx[:,-2]-=1/t.B;xx[:,-1]+=d.flatten()
        nxt=model.scores(xx).reshape(len(row),2,h,20)
        mask=(xx[:,2:22]>xx[:,22:42]).reshape_as(nxt)
        nxt=nxt.masked_fill(~mask,-1e5)
        wt=torch.stack([1-q[row],q[row]],1)
        if adaptive:
            m=nxt.amax(-1)
            if not force:m=m.clamp_min(0)
            extra=(m.mean(2)*wt).sum(1)
        else:
            extra,best=(nxt.mean(2)*wt[:,:,None]).sum(1).max(1)
            commit[row,act]=best if force else torch.where(extra>0,best,20)
            if not force:extra=extra.clamp_min(0)
        first[row,act]+=extra
    if not adaptive:t.commit=commit.cpu().numpy()
    return first.cpu().numpy()
