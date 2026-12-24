"""Batched replay of the V1 PPO+World workflow. Reserve confirm for final review."""
from .rsi import *
from rsi_tsc.world import risk_logit
class OldPlanner:
    def __init__(self,model):
        self.model=model;self.scale=model.scale.clone();self.cache={}
    @torch.no_grad()
    def __call__(self,t):
        key=hashlib.sha256(t.x.tobytes()).digest()
        if key in self.cache:return self.cache[key][0]
        x=tensor(t.x)
        def imagine(x):
            mu,sd,rho=self.model.net(x);z,w=self.model.eps.T
            d=mu[...,0,None]+sd[...,0,None]*self.scale[:,None]*z
            v=mu[...,1,None]+sd[...,1,None]*(rho[...,None]*z+(1-rho.square()).sqrt()[...,None]*w)
            p=(x[:,None,-1:]+d).sigmoid()
            return entropy(p.mean(2))-entropy(p).mean(2),d,v
        ig,d,v=imagine(x);q=ig-.025
        r,a=np.nonzero(t.legal&(t.m.sum(1)<3)[:,None])
        for j in range(0,len(a),128):
            b=torch.as_tensor(r[j:j+128],device='cuda');act=torch.as_tensor(a[j:j+128],device='cuda')
            xx=x[b].repeat_interleave(16,0);aa=act.repeat_interleave(16)
            ix=torch.arange(len(xx),device='cuda')
            xx[ix,22+aa]=1;xx[ix,42+aa]=v[b,act].flatten();xx[:,-2]-=.25;xx[:,-1]+=d[b,act].flatten()
            future=(imagine(xx)[0]-.025).masked_fill(xx[:,2:22]<=xx[:,22:42],-1e5)
            q[b,act]+=future.amax(1).clamp_min(0).view(-1,16).mean(1)
        self.cache[key]=(q.cpu().numpy(),(d.mean(2)+x[:,-1:]).cpu().numpy(),d.std(2,unbiased=False).cpu().numpy())
        return self.cache[key][0]
    def update(self,env,r):
        counts=np.zeros(20);sq=np.zeros(20)
        for _,t,a in r.states:
            _,mu,sd=self.cache[hashlib.sha256(t.x.tobytes()).digest()]
            j=np.flatnonzero(a<20);k=a[j];m=t.m[j].copy();m[np.arange(len(k)),k]=1
            z=logit(env.predict(t.i[j],m))
            err=((z-mu[j,k])/sd[j,k].clip(1e-5))**2
            np.add.at(counts,k,1);np.add.at(sq,k,err.clip(max=25))
        self.scale=(self.scale*tensor(np.sqrt((sq+32)/(counts+32)))).clamp(.25,4)
        self.cache.clear()

def old_evolve(env,initial,world,arm,folder,rounds):
    model=deepcopy(initial);planner=OldPlanner(world)
    pol=Policy(env,model,base=planner)
    corr=np.zeros(len(POOL));visits=np.zeros(len(POOL))
    memory=None;logs=[];history=[]
    def snapshot(rule):
        return (deepcopy(model.policy.state_dict()),planner.scale.clone(),rule)
    history.append(snapshot(None))
    discover=env.s['discover'];verify=env.s['verify']
    def gain(ids,batch,raw):
        delta=utility(env,batch)-utility(env,raw)
        v=weighted_centers(env,ids,delta)
        return v.mean()-.25*v.std(),delta
    for k in range(1,rounds+1):
        raw=simulate(env,discover,4,pol,record=True)
        if arm=='LegacyError':
            planner.update(env,raw)
            raw=simulate(env,discover,4,pol)
        proposals=[simulate(env,discover,4,pol,rule=r) for r in POOL]
        gains=np.array([gain(discover,x,raw)[0] for x in proposals])
        shortlist=[j for j in np.argsort(-gains-corr) if proposals[j].edits][:3]
        bare=simulate(env,verify,4,pol)
        def value(r):return gain(verify,simulate(env,verify,4,pol,rule=r),bare)[0]
        vs={j:value(POOL[j]) for j in shortlist}
        if arm!='LegacyFixed':
            for j,v in vs.items():
                visits[j]+=1;corr[j]+=(v-gains[j]-corr[j])/visits[j]
        choices=[None,memory]+[POOL[j] for j in shortlist]
        memory=max(choices,key=lambda r:value(r) if r else 0)
        pairs=[]
        if memory:
            batch=proposals[POOL.index(memory)]
            delta=gain(discover,batch,raw)[1]
            pairs=[(*edit,float(delta[i])) for i,edit in batch.edits.items() if delta[i]>.02]
        teach(model,pairs)
        history.append(snapshot(memory))
        now=simulate(env,verify,4,pol,rule=memory)
        diff=weighted_centers(env,verify,utility(env,now)-utility(env,bare))
        logs.append(dict(round=k,accepted=True,gate_pass=bool(diff.mean()>0 and diff.min()>=-.02),verify=diff.mean(),worst_verify=diff.min(),states=len(discover),branches=len(discover)*len(POOL),patients=len(discover),verify_n=len(verify),updates=int(bool(pairs)),rule=str(memory)))
        torch.save(dict(state=history[-1],correction=corr,visits=visits,optim=model.policy.optimizer.state_dict()),folder/f'round{k}.pt')
    return history,logs
