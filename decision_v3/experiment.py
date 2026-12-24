from .audits import *
from .legacy import old_evolve,OldPlanner
from rsi_tsc.report import select_threshold
import random,gc,traceback
from contextlib import contextmanager
torch.set_num_threads(1)

@contextmanager
def timing(folder,name):
    w=time.time();c=time.process_time()
    a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record()
    try:yield
    finally:
        b.record();b.synchronize()
        with (folder/'costs.jsonl').open('a') as f:
            print(json.dumps(dict(method=name,wall=time.time()-w,cpu=time.process_time()-c,cuda_elapsed=a.elapsed_time(b)/1000,peak_mb=torch.cuda.max_memory_allocated()/2**20)),file=f)
def atom(obj,p):
    tmp=p.with_suffix('.tmp');torch.save(obj,tmp);tmp.replace(p)
def cached(folder,key,fn):
    p=folder/(key+'.pt')
    if p.exists():return torch.load(p,weights_only=False,map_location=None)
    with timing(folder,key):
        print('fit',key,flush=True)
        v=fn();atom(v,p);return v
def static_list(env):
    return {k:static(env,k) for k in ['Initial','Random','Fixed','HPV_First','Clinical_First','Clinical_Only']}

def sample_eval(env,ids,B,r,th,y,record):
    # Only the isolated scorer receives outcomes.
    yy=y[r.i]
    assert np.isin(yy,[0,1]).all()
    loss=probability_loss(yy,r.p,2);u=-loss-.025*r.calls
    assert np.all(np.isfinite(u))
    n=len(ids);mean=lambda v:v.reshape(n,-1).mean(1)
    reg=np.zeros(len(r.i));steps=np.zeros(len(r.i));tel=np.zeros(len(r.i))
    if record:
        for ix,t,a in r.states:
            d,_=env.expand(t)
            g=branch_gain(y[t.i,None].astype(float),t.z[:,None],t.z[:,None]+d,1)
            b=np.c_[np.where(t.legal,g,-np.inf),np.zeros(len(t.i))]
            gain=b[np.arange(len(a)),a]
            reg[ix]+=b.max(1)-gain;steps[ix]+=1;tel[ix]+=gain
        p0=env.predict(r.i,empty(r.i))
        assert np.max(abs(tel-(u+probability_loss(yy,p0,2))))<1e-8
    return pd.DataFrame(dict(idx=ids,y=y[ids],p=mean(r.p),calls=mean(r.calls),loss=mean(loss),utility=mean(u),pred=mean(r.p>=th),stop=mean(r.stop),regret=mean(reg) if record else np.nan,decisions=mean(steps),**{k:mean(r.m[:,mods[:-1]==k].sum(1)) for k in set(mods[:-1])}))
def evaluate(env,ids,B,policy,th,y,folder,meta,force=False,rule=None,greedy=False):
    draws=4 if hasattr(policy,'prob') and not greedy else 1
    r=simulate(env,ids,B,policy,force,draws,greedy=greedy,rule=rule,record=True)
    row=sample_eval(env,ids,B,r,th,y,True)
    tag='_'.join(str(meta[k]) for k in sorted(meta))
    np.savez_compressed(folder/(tag+'.npz'),i=r.i,p=r.p,actions=r.acts,calls=r.calls)
    return row.assign(**meta)

def task(site,seed,B,kind,folder,smoke=False,mb=128):
    np.random.seed(seed);torch.manual_seed(seed);random.seed(seed)
    epochs=2 if smoke else 100;rounds=1 if smoke else 6
    c,s,d=load(site,seed)
    y=c.labels.astype(int).copy();c.labels=c.labels.astype(int);c.labels[s['test']]=-1
    ids=s['verify'] if smoke else s['test']
    if smoke:ids=ids[:24]
    train=s['train'];dev=s['discover'];verify=s['verify']
    with timing(folder,'Reader_OOF'):
        env=Replay(c,s,d,seed,kind,folder)
    base=static_list(env)
    cal=s['cal'];cr=simulate(env,cal,4,base['Fixed'])
    threshold=select_threshold(c.labels[cal],cr.p,.75)
    params=dict(threshold=threshold,fixed=env.fixed.tolist(),n=len(ids),smoke=smoke,train=len(train),verify=len(verify),confirm=len(s['confirm']),seed=seed,kind=kind,budget=B)
    # Initial policy for the fourth, label-free trajectory is fitted only to training prefixes.
    with timing(folder,'state_bank'):
        pilot=statebank(env,train,B)
        # Cross-fitted one-step policy for training prefixes, final fit for development/test.
        def warm(idx):
            return regression(feature(pilot),pilot.G,pilot.legal,idx*pilot.weights)[:,:20]
        split=env.groups[pilot.i]
        warmup=np.stack([warm(split!=j) for j in range(4)])
        def initial(t):
            return np.einsum('ij,ijk->ik',feature(t),warmup[env.groups[t.i]])
        bank=statebank(env,train,B,initial);val=statebank(env,dev,B,initial)
        q=Q(bank,env);params.update(mechanisms(env,bank,folder))
    models={}
    names=['M1','M5','mask'] if kind=='R2' else ['M1','M2','M5','mask'] if B!=4 else ['M1','M2','M3','M4','M5_noCK','M5','mask','M0']
    for name in names:
        models[name]=cached(folder,name,lambda:Method(name,64,q,seed).fit(bank,val,epochs,mb))
    policies={**base,**models,'Population':population(bank)}
    if kind=='R1' and B==4:
        with timing(folder,'PPO_One'):ppo_model,one=ppo(env,folder,smoke) if not (folder/'one.pt').exists() else (MaskablePPO.load(folder/'ppo.zip',device='cpu'),torch.load(folder/'one.pt',weights_only=False))
        policies.update(PPO=Policy(env,ppo_model),One=Policy(env,ppo_model,one),DIME=Dime(env,B,folder))
        policies['PPO_World']=Policy(env,ppo_model,base=OldPlanner(models['M0']))
    candidates=['Fixed','HPV_First','Clinical_First','Clinical_Only','Random']
    def devvalue(p):return weighted_centers(env,verify,utility(env,simulate(env,verify,B,p))).mean()
    best=max(candidates,key=lambda k:devvalue(base[k]))
    policies['BestStatic']=base[best];params['static']=best
    # Mixture with a no-query component is required because both static orders exhaust B.
    goal=simulate(env,verify,B,models['M5']).calls.mean()
    params['target_calls']=goal
    for k in ['Fixed','Random']:
        rng=np.random.default_rng(seed+356)
        use=rng.random(len(c.ids))<goal/B
        policies['CostMatch'+k]=lambda t,use=use,k=k:np.where(use[t.i,None],base[k](t),-1.)
    # Guard against hidden evidence leaking into action inputs.
    j=train[:6];m=probe_mask(j,B)
    cache=env.cache;env.cache={};a=env.state(j,m,B);prior=c.evidence[j].copy();lab=c.labels[j].copy()
    try:
        env.cache={};c.evidence[j]=np.where(m[:,:,None],prior,1000);c.labels[j]=1-lab
        b=env.state(j,m,B);np.testing.assert_array_equal(a.x,b.x)
        for name,p in policies.items():
            np.testing.assert_allclose(p(a),p(b),atol=1e-5)
    finally:env.cache=cache;c.evidence[j]=prior;c.labels[j]=lab
    paths=[];logs=[];legacy=[]
    if B==4:
        for name in ['M1','M5']:
            arms=['Full'] if kind=='R2' else ['FineTune','Short','Long','LongKL','Full','RobustNoKL','JointWM','GateKL','Ungated']
            for arm in arms:
                key=name+'_'+arm
                target=folder/key;target.mkdir(exist_ok=True)
                hist,events,bestk,final,lower=cached(target,'run',lambda:recurse(env,models[name],bank,arm,target,rounds))
                logs.extend([dict(start=name,arm=arm,chosen=bestk,final=final,lower=lower,**row) for row in events])
                paths.append((name,arm,target,final,bestk))
                del hist
        if kind=='R1':
            for arm in ['LegacyFixed','LegacyJoint','LegacyError']:
                target=folder/arm;target.mkdir(exist_ok=True)
                hist,events=cached(target,'run',lambda:old_evolve(env,ppo_model,models['M0'],arm,target,rounds))
                logs.extend([dict(start='PPO_World',arm=arm,chosen=rounds,final=rounds,lower=0,**row) for row in events])
                legacy.append((arm,hist))
    if logs:pd.DataFrame(logs).to_csv(folder/'acceptance.csv',index=False)
    (folder/'FROZEN.json').write_text(json.dumps(params,indent=2))
    print('frozen',site,seed,B,kind,flush=True)
    # No targets were available through the cohort for the held-out patients.
    assert np.all(c.labels[s['test']]==-1)
    before=env.state(ids,empty(ids),B)
    # Blind the evaluator from the true outcome and rerun the full first decisions.
    sample=ids[:8]
    probe=env.state(sample,empty(sample),B)
    first={k:p(probe) for k,p in policies.items()}
    backup=c.labels[sample].copy();c.labels[sample]=1-y[sample]
    try:
        for k,p in policies.items():np.testing.assert_allclose(first[k],p(probe),atol=1e-6)
    finally:c.labels[sample]=backup
    # Fixed state bank for post-freeze scoring, never passed as training data.
    blind=deepcopy(c);blind.labels=y
    from copy import copy
    scorer=copy(env);scorer.c=blind
    held=statebank(scorer,ids,B,initial)
    rankings=[];diag=[];rows=[]
    for name,p in policies.items():
        if name not in ['Initial','BestStatic'] and not name.startswith('CostMatch'):
            rankings.append(dict(method=name,**rank_audit(held,p(held))))
        if name in ['M4','M5_noCK','M5']:diag.append(dict(method=name,**diagnostics(p,held)))
    if B==4:
        for adaptive in [False,True]:
            rankings.append(dict(method='M6' if adaptive else 'M6_fixed',**rank_audit(held,plan(models['M5'],held,adaptive))))
    pd.DataFrame(rankings).to_csv(folder/'ranking.csv',index=False)
    pd.DataFrame(diag).to_csv(folder/'diagnostics.csv',index=False)
    def add(pol,method,protocol='stop',start='A',k=0,status='deployed',rule=None,greedy=False):
        meta=dict(method=method,protocol=protocol,start=start,round=k,status=status)
        rows.append(evaluate(env,ids,B,pol,threshold,y,folder,meta,protocol=='strict',rule,greedy))
    allm=c.available[ids];allr=NS(p=env.predict(ids,allm),i=ids,calls=allm.sum(1),stop=np.zeros(len(ids)),m=allm)
    rows.append(sample_eval(env,ids,B,allr,threshold,y,False).assign(method='All',protocol='outside',start='A',round=0,status='deployed'))
    with timing(folder,'A_evaluation'):
        for force in [False,True]:
            mode='strict' if force else 'stop'
            for name,p in policies.items():
                if force and (name in ['Initial','Clinical_Only'] or name.startswith('CostMatch')):continue
                add(p,name,mode)
            if B==4:
                for name,adaptive,paired in [('M6',True,False),('M6_pair',True,True),('M6_fixed',False,True)]:
                    add(Two(models['M5'],adaptive,force,paired),name,mode)
    for name in ['M1','M5'] if B==4 else []:
        init=Stochastic(models[name],max(.05,float(models[name](bank)[bank.legal].std())))
        add(init,'Frozen','sample',name)
        add(init,'Frozen','greedy',name,greedy=True)
    for name,arm,target,final,bestk in paths:
        hist=torch.load(target/'run.pt',weights_only=False)[0]
        memo={}
        for k,(cand,kept) in enumerate(hist):
            if k==0:continue
            for status,pol in [('candidate',cand),('deployed',kept)]:
                key=fingerprint(pol)
                if key in memo:rows.append(memo[key].assign(round=k,status=status))
                else:
                    add(pol,arm,'sample',name,k,status);memo[key]=rows[-1]
            add(kept,arm,'greedy',name,k,greedy=True)
        for status,k in [('final',final),('selected',bestk)]:
            add(hist[k][1],arm,'sample',name,k,status)
    for arm,hist in legacy:
        mod=deepcopy(ppo_model)
        for k,(state,scale,rule) in enumerate(hist):
            mod.policy.load_state_dict(state)
            pl=OldPlanner(models['M0']);pl.scale=scale
            if k==0 and arm!='LegacyFixed':continue
            add(Policy(env,mod,base=pl),arm if k else 'Frozen','greedy','PPO_World',k,rule=rule)
    df=pd.concat(rows,ignore_index=True)
    assert df.groupby(['method','protocol','start','round','status']).size().eq(len(ids)).all()
    assert df[['loss','utility','p']].notna().all().all()
    df.to_csv(folder/'evaluation.csv.gz',index=False)
    print('evaluated',len(df),flush=True)
