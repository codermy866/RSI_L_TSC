"""Matched-state offline audit of the original budget-four trajectories."""
from .common import *
from rsi_tsc.world import Dynamics,Planner,risk_logit
from rsi_tsc.replay import observed_features
from scipy.stats import rankdata
import joblib,torch
from collections import defaultdict
torch.set_num_threads(1)
mods=np.array(['HPV','TCT']+['Colposcopy']*6+['OCT']*12)
def audit(path,h,c,s):
    site=h['args']['holdout'];seed=h['args']['seed']
    reader=joblib.load(path/'reader.joblib')
    index={c.ids[i]:i for i in s['test']}
    states={};selected=[];slots=c.slots
    for row in map(json.loads,open(path/'traces.jsonl')):
        if row['scenario']!='original':continue
        i=index[row['patient_id']];mask=0;prev='';streak=0
        for step in row['trace']:
            j=states.setdefault((i,mask),len(states))
            if step['action']=='STOP':a=20;mod='STOP'
            else:
                a=slots.index(step['action']);mod=mods[a]
                assert not mask&(1<<a) and c.available[i,a]
                mask|=1<<a
            streak=streak+1 if mod==prev else 1;prev=mod
            selected.append((j,row['method'],a,mod,streak,step['before'],step['after']))
    ids=np.array([k[0] for k in states]);seen=np.array([k[1] for k in states])[:,None]&(1<<np.arange(20))>0
    legal=c.available[ids]&~seen
    def predict(ii,m):
        return np.concatenate([reader.predict_proba(observed_features(c,ii[j:j+2048],m[j:j+2048]))[:,1] for j in range(0,len(ii),2048)])
    before=predict(ids,seen);y=c.labels[ids]
    r,a=np.nonzero(legal);after=np.zeros_like(legal,float)
    for st in range(0,len(r),4096):
        rr=r[st:st+4096];aa=a[st:st+4096];m=seen[rr].copy()
        m[np.arange(len(rr)),aa]=1
        after[rr,aa]=predict(ids[rr],m)
    # Singleton contributions are taken from the corresponding empty prefix.
    single=after[[states[i,0] for i in ids]]
    empty=before[[states[i,0] for i in ids]]
    x=np.c_[c.initial[ids],c.available[ids],seen,(risk_logit(single)-risk_logit(empty[:,None]))*seen,risk_logit(before)]
    ck=torch.load(path/'world.pt',map_location='cpu',weights_only=True)
    net=Dynamics(x.shape[1],20);net.load_state_dict(ck['state']);net.eval()
    assert ck['support'].numpy()[legal.any(0)].all()
    gains=probability_loss(y,before,2)[:,None]-probability_loss(y[:,None],after,2)
    netgain=gains-.025
    selected=pd.DataFrame(selected,columns='state method a mod streak before after'.split())
    st=selected.state.values;act=selected.a.values
    assert np.allclose(before[st],selected.before) and np.allclose(np.c_[after,before][st,act],selected.after)
    selected['net']=np.c_[netgain,np.zeros(len(ids))][st,act]
    oracle=np.maximum(0,np.where(legal,netgain,-np.inf).max(1))
    selected['regret']=oracle[st]-selected.net
    selected['top']=np.isclose(selected.regret,0,atol=1e-9)
    for mod in np.unique(mods):selected['has_'+mod]=legal[:,mods==mod].any(1)[st]
    frames=[];rankings=[]
    for name,scale in [('raw',torch.ones(20)),('scaled',ck['scale'])]:
        pl=Planner(net,scale,ck['support'],1,seed,16)
        with torch.no_grad():
            X=torch.tensor(x,dtype=torch.float32)
            mu,sd,_=net(X)
            ig,delta,_,pr=pl.imagine(X)
        ig=ig.numpy();sd=sd[:,:,0].numpy()*scale.numpy();pr=pr.mean(-1).numpy()
        choice=np.c_[np.where(legal,ig-.025,-np.inf),np.zeros(len(ids))].argmax(1)
        if name=='scaled':
            sel=selected[selected.method=='wm_one']
            assert np.array_equal(choice[sel.state],sel.a.values)
        best=np.where(legal,ig,-np.inf).argmax(1)
        value=np.c_[netgain,np.zeros(len(ids))][np.arange(len(ids)),choice]
        rx=rankdata(np.where(legal,ig,np.nan),axis=1,nan_policy='omit')
        ry=rankdata(np.where(legal,netgain,np.nan),axis=1,nan_policy='omit')
        def center(z):return np.nan_to_num(z-np.nanmean(z,axis=1)[:,None])
        u,v=center(rx),center(ry)
        def corr(u,v):return (u*v).sum(1)/np.maximum(1e-12,np.sqrt((u*u).sum(1)*(v*v).sum(1)))
        s1,s2=np.triu_indices(20,1)
        tau=corr(np.nan_to_num(np.sign(rx[:,s1]-rx[:,s2])),np.nan_to_num(np.sign(ry[:,s1]-ry[:,s2])))
        ranking=pd.DataFrame(dict(scale=name,depth=seen.sum(1),rho=corr(u,v),tau=tau,top=np.isclose(netgain[np.arange(len(ids)),best],np.where(legal,netgain,-np.inf).max(1)),regret=oracle-value,oracle=oracle,realized=value,stop=choice==20))
        rankings.append(ranking)
        q=pd.DataFrame(dict(scale=name,state=r,mod=mods[a],depth=seen.sum(1)[r],ig=ig[r,a],sd=sd[r,a],pred_delta=pr[r,a]-before[r],real_delta=after[r,a]-before[r],gain=gains[r,a],net=netgain[r,a],profitable=netgain[r,a]>0,selected=(choice[r]==a)))
        frames.append(q)
    def save(d,file):
        d['center']=site;d['seed']=seed
        d.to_csv(work/f'{file}_{site}_{seed}.csv.gz',index=False)
    save(pd.concat(frames),'candidates');save(pd.concat(rankings),'rank');save(selected,'chosen')
    print(site,seed,len(ids),len(r),flush=True)
if __name__=='__main__':
    for args in folds():audit(*args)
