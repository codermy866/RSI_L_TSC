from .game import *
from .decision_math import mirror_step
from rsi_tsc.improver import POOL,teach
import time
from scipy.special import log_softmax

def feature(t):return np.c_[t.x,np.ones(len(t.i))]
class Stochastic:
    def __init__(self,model,temp):
        self.model=model;self.temp=temp
        self.delta=np.zeros((65,21))
    def prob(self,t):
        x=np.c_[self.model(t)/self.temp,np.zeros(len(t.i))]+feature(t)@self.delta
        p=softmax(scores(t,x.clip(-25,25)),axis=1)
        assert (p[:,:20][~t.legal]==0).all() and np.all(p[:,-1]>0)
        return p
def rollout(env,policy,ids,seed):
    result=simulate(env,ids,4,policy,seed=seed,record=True)
    i=np.concatenate([z.i for _,z,_ in result.states]);m=np.vstack([z.m for _,z,_ in result.states])
    t=env.state(i,m,4)
    r,a=np.nonzero(t.legal);post=m[r].copy();post[np.arange(len(r)),a]=True
    # Shared uniforms across all forced first actions within a state.
    p0=env.predict(i[r],post);after=p0.copy()
    u=np.random.default_rng(seed+7).random((3,len(i)))
    terminal=post.copy();active=np.ones(len(r),bool)
    for j in range(3):
        b=np.flatnonzero(active&(terminal.sum(1)<4))
        if not len(b):break
        s=env.state(i[r[b]],terminal[b],4)
        act=categorical(policy.prob(s),u[j,r[b]])
        ok=act<20
        assert s.legal[np.arange(len(b))[ok],act[ok]].all()
        active[b[~ok]]=False;terminal[b[ok],act[ok]]=True
    after=env.predict(i[r],terminal)
    calls=terminal.sum(1)-m[r].sum(1)
    y=env.c.labels[i[r]].astype(float)
    g=branch_gain(y,t.z[r],logit(after),calls)
    assert np.allclose(g,probability_loss(y,t.p[r],2)-probability_loss(y,after,2)-calls*.025,atol=1e-9)
    long=np.zeros((len(i),21));short=long.copy()
    long[r,a]=g;short[r,a]=branch_gain(y,t.z[r],logit(p0),1)
    # Last column is the STOP branch: unchanged risk and zero remaining calls.
    return t,long,short,dict(i=i,seen=m@bits,row=r,action=a,p_final=after,calls=calls,p_before=t.p,p_first=p0)
def regression(X,Y,L,w):
    # Different legal sets per service. Never treat invalid offers as zero targets.
    out=np.zeros((X.shape[1],21));reg=3*np.eye(X.shape[1])
    for j in np.flatnonzero(L.any(0)):
        b=(w>0)&L[:,j];v=X[b];wt=v.T*w[b]
        out[:,j]=np.linalg.solve(wt@v+reg,wt@Y[b,j])
    return out
def estimates(env,t,Y,robust,seed):
    x=feature(t);i=t.i;c=env.c.centers[i]
    p=np.zeros_like(Y);u=p.copy();b=p.copy()
    rng=np.random.default_rng(seed)
    for g in range(3):
        a=env.groups[i]!=g;test=~a
        def pred(w):return x[test]@regression(x,Y,t.legal,w)
        p[test]=pred(a.astype(float))
        if robust:
            group=np.stack([pred(a*(c!=site)) for site in np.unique(c[a])])
            people=np.unique(i[a])
            boot=np.stack([pred(np.bincount(rng.choice(people,len(people)),minlength=len(env.c.ids))[i]*a) for _ in range(5)])
            pi=t.pi[test]
            p[test]=group.mean(0)
            u[test]=(group-(group*pi).sum(2,keepdims=True)).std(0)
            b[test]=(boot-(boot*pi).sum(2,keepdims=True)).std(0)
    return p,u,b
def weighted_centers(env,ids,d):
    centers=env.c.centers[ids]
    return np.array([d[centers==c].mean() for c in np.unique(centers)])
def compare_policy(env,ids,old,new,draws=4):
    a=simulate(env,ids,4,old,draws=draws);b=simulate(env,ids,4,new,draws=draws)
    delta=(utility(env,b)-utility(env,a)).reshape(len(ids),draws).mean(1)
    return weighted_centers(env,ids,delta),delta
def confirm(env,ids,delta):
    rng=np.random.default_rng(env.seed);vals=[]
    for site in np.unique(env.c.centers[ids]):
        ix=np.where(env.c.centers[ids]==site)[0]
        vals.append(delta[rng.choice(ix,(2000,len(ix)))].mean(1))
    return np.quantile(np.mean(vals,axis=0),.025)
def joint_update(env,t,model):
    target=env.targets(t)
    net=model.net;net.train()
    opt=torch.optim.AdamW(net.parameters(),lr=.0002)
    x=tensor(t.x);l=tensor(t.legal)
    for _ in range(3):
        raw=model.raw(x)
        if model.name=='M1':loss=(raw-tensor(target.G)).square()
        else:loss=distribution_loss(unpack(raw),tensor(target.d),tensor(target.v),tensor(target.y[:,None]))
        opt.zero_grad();((loss*l).sum()/l.sum()).backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
    net.eval()

def distill(env,current,t,long,short,arm,seed):
    pi=current.prob(t);t.pi=pi;legal=np.c_[t.legal,np.ones(len(t.i),bool)]
    cand=deepcopy(current)
    robust=arm in ['Full','JointWM','RobustNoKL','Ungated']
    if arm=='FineTune':Q=long;u=b=np.zeros_like(Q)
    else:Q,u,b=estimates(env,t,short if arm=='Short' else long,robust,seed)
    adv=Q-(pi*Q).sum(1,keepdims=True)
    scale=max(adv[legal].std(),1e-5)
    adj=(adv-.5*u-.5*b)/scale
    kl=arm in ['LongKL','Full','JointWM','Ungated','GateKL']
    target=mirror_step(pi if kl else np.ones_like(pi),adj,legal)
    if arm=='JointWM':joint_update(env,t,cand.model)
    before=cand.prob(t)
    # Same number of full-state supervised optimizer steps, including fine-tuning.
    x=torch.as_tensor(feature(t),dtype=torch.float64)
    base=torch.as_tensor(np.log(before.clip(1e-32)),dtype=torch.float64)
    mask=torch.tensor(legal)
    delta=torch.zeros((65,21),dtype=torch.float64,requires_grad=True)
    opt=torch.optim.Adam([delta],lr=.02)
    for _ in range(12):
        logits=(base+x@delta).masked_fill(~mask,-1e4)
        loss=-(torch.tensor(target)*logits.log_softmax(1)).sum(1).mean()
        opt.zero_grad();loss.backward();opt.step()
    step=delta.detach().numpy()
    def actual(f):
        cand.delta=current.delta+f*step
        p=cand.prob(t)
        return np.mean((p*np.log(p.clip(1e-32)/pi.clip(1e-32))).sum(1))
    radius=.08
    factor=1.;v=actual(factor)
    while kl and v>radius and factor>1e-5:
        factor*=.5;v=actual(factor)
    assert np.isfinite(v)
    return cand,dict(kl=v,within=bool(not kl or v<=radius),scale=scale,uncertainty=u[legal].mean(),bootstrap=b[legal].mean(),step=factor,updates=12)
def fingerprint(pol):
    h=hashlib.sha256(pol.delta.tobytes())
    for x in pol.model.net.state_dict().values():h.update(x.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def guard(env,t,pol):
    # Rebuild state with all unread values perturbed, without any score cache.
    j=t.i[:1];m=t.m[:1];c=env.c;save=c.evidence[j].copy();lab=c.labels[j].copy()
    cache=env.cache
    try:
        env.cache={};a=env.state(j,m,4);p=pol.prob(a)
        c.evidence[j]=np.where(m[:,:,None],save,999.);c.labels[j]=1-lab;env.cache={}
        b=env.state(j,m,4);np.testing.assert_array_equal(a.x,b.x)
        np.testing.assert_allclose(p,pol.prob(b),atol=1e-6)
    finally:c.evidence[j]=save;c.labels[j]=lab;env.cache=cache

def recurse(env,model,bank,arm,folder,rounds):
    tm=time.time()
    start=Stochastic(model,max(.05,float(model(bank)[bank.legal].std())))
    history=[(start,start)];logs=[];best=0;bestscore=0.
    curr=start
    for k in range(1,rounds+1):
        tic=time.time();cpu=time.process_time()
        seed=env.seed+113*k
        t,long,short,log=rollout(env,curr,env.s['train'],seed)
        np.savez_compressed(folder/f'branches{k}.npz',**log)
        guard(env,t,curr);digest=fingerprint(curr)
        cand,diag=distill(env,curr,t,long,short,arm,seed)
        guard(env,t,cand)
        delta,_=compare_policy(env,env.s['verify'],curr,cand)
        accepted=bool(diag['within'] and delta.mean()>0 and delta.min()>=-.02)
        conservative=arm in ['Full','JointWM','RobustNoKL','GateKL']
        keep=accepted if conservative else True
        if keep:curr=cand
        else:assert digest==fingerprint(curr)
        history.append((cand,curr))
        score,_=compare_policy(env,env.s['verify'],start,curr)
        if keep and score.mean()>bestscore:best=k;bestscore=score.mean()
        logs.append(dict(round=k,wall=time.time()-tic,cpu=time.process_time()-cpu,labels=len(t.i),accepted=keep,gate_pass=accepted,verify=delta.mean(),worst_verify=delta.min(),states=len(t.i),branches=len(log['row'])+len(t.i),patients=len(np.unique(t.i)),verify_n=len(env.s['verify']),**diag))
        torch.save(dict(delta=cand.delta,model=cand.model.net.state_dict(),kept=keep,retained=curr.delta,retained_world=curr.model.net.state_dict(),seed=seed,temp=cand.temp),folder/f'round{k}.pt')
    final=best;low=0.
    conservative=arm in ['Full','JointWM','RobustNoKL','GateKL']
    if conservative and best:
        _,d=compare_policy(env,env.s['confirm'],start,history[best][1])
        low=float(confirm(env,env.s['confirm'],d))
        if low<=0:final=0
    if not conservative:final=rounds
    return history,logs,best,final,low
