from pathlib import Path
from types import SimpleNamespace as NS
import os,json,hashlib,joblib
import numpy as np,pandas as pd,torch
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.special import expit,logit
from rsi_tsc.data import load_cohort,load_settings,file_sha256
from rsi_tsc.replay import random_states,probability_loss
from decision_v2.readers import inputs,design,Neural,fit_deep,masks
from .decision_math import parts,branch_gain
out=Path(os.environ['OUT']);priv=out/'private';old=Path(os.environ['ROOT']);v2=Path(os.environ['WORK'])
cfg=json.loads(Path('decision_v3/config.json').read_text())
config=load_settings('configs/agent6.json')
mods=np.array(['HPV','TCT']+['Colpo']*6+['OCT']*12+['STOP'])
sites=['enshi','jingzhou','shiyan','wuda','xiangyang']
bits=1<<np.arange(20)
def load(site,seed):
    d=old/'solver'/f'center{sites.index(site)}_seed{seed}'
    h=json.loads((d/(d/'DONE').read_text()/'protocol.json').read_text())
    assert h['sha256']==file_sha256(os.environ['DATA']) and h['args']['seed']==seed
    s={k:np.array(v) for k,v in h['partitions'].items()}
    c=load_cohort(os.environ['DATA'],config)
    assert sorted(np.concatenate(list(s.values())))==list(range(935))
    assert set(s['test'])==set(np.flatnonzero(c.centers==site))
    assert len(set(c.ids))==935 and c.labels.sum()==273 and c.available[:,:2].all(1).sum()==506
    assert not c.available[:,5:8].any() and c.available[:,2:5].all() and c.available[:,8:].all()
    return c,s,v2/'readers'/f'{site}_{seed}'
def random_order(c,seed):
    rng=np.random.default_rng(seed)
    return np.array([rng.permutation(20) for _ in c.ids])
def checks():
    rows=[]
    for site in sites:
      for seed in cfg['seeds']:
        c,s,d=load(site,seed)
        r=joblib.load(d/'R1_1.joblib')
        assert r[-1].C==.001 and r[-1].n_features_in_==877
        oldpred=pd.read_csv(d/'predictions.csv.gz').query("reader=='R1' and weight==1 and calibration=='raw' and split=='test'")
        ids=s['test'];av=c.available[ids]
        fixed=json.loads((d/'fit.json').read_text())['order']
        for name,m in [('initial_only',np.zeros_like(av)),('fixed_order',masks(c,ids,np.tile(fixed,(len(ids),1)))),('random',masks(c,ids,random_order(c,seed)[ids])),('all_evidence',av)]:
            p=r.predict_proba(design(c,ids,m,True))[:,1]
            ref=oldpred[oldpred.policy==name].set_index('id').loc[c.ids[ids]].p.to_numpy()
            assert np.max(abs(p-ref))<1e-8
            rows.append(dict(center=site,seed=seed,policy=name,n=len(ids),positive=c.labels[ids].sum(),both=av[:,:2].all(1).sum(),hpv=av[:,0].sum(),tct=av[:,1].sum(),max_error=max(abs(p-ref)),loss=probability_loss(c.labels[ids],p,1).mean(),split_hash=hashlib.sha256(json.dumps({k:x.tolist() for k,x in s.items()}).encode()).hexdigest(),reader_hash=file_sha256(d/'R1_1.joblib')))
    pd.DataFrame(rows).to_csv(out/'reader_check.csv',index=False)
def cross(c,ix,seed):
    return [(ix[a],ix[b]) for a,b in StratifiedKFold(3,shuffle=True,random_state=seed).split(ix,c.labels[ix])]
def fit_lr(c,ix,seed):
    ii,m=random_states(c,ix,6,16,seed)
    return make_pipeline(StandardScaler(),LogisticRegression(C=.001,max_iter=1000)).fit(design(c,ii,m,True),c.labels[ii])
def empty(ids):return np.zeros((len(ids),20),bool)
class Replay:
    def __init__(self,c,s,d,seed,kind,folder):
        self.c=c;self.s=s;self.seed=seed;self.kind=kind
        self.fixed=np.array(json.loads((d/'fit.json').read_text())['order'])
        self.rand=random_order(c,seed)
        self.groups=np.full(len(c.ids),3);self.cache={};self.models=[]
        for j,(tr,val) in enumerate(cross(c,s['train'],seed)):
            assert not set(tr)&set(val)
            self.groups[val]=j
            if kind=='R1':model=fit_lr(c,tr,seed)
            else:model=fit_deep(c,*random_states(c,tr,6,16,seed),seed,False,1,'cuda')[0].cpu()
            self.models.append(model)
        if kind=='R1':self.models.append(joblib.load(d/'R1_1.joblib'))
        else:
            m=Neural(False);m.load_state_dict(torch.load(d/'R2_1.pt',map_location='cpu',weights_only=True));self.models.append(m.eval())
        joblib.dump((self.groups,self.models[:3]),folder/'oof.joblib')
    @torch.no_grad()
    def predict(self,i,m):
        assert not (m&~self.c.available[i]).any()
        k=(i.astype(np.int64)<<20)+(m@bits)
        unknown=np.fromiter((int(x) not in self.cache for x in k),bool,len(k))
        if unknown.any():
            _,ix=np.unique(k[unknown],return_index=True);ix=np.flatnonzero(unknown)[ix]
            for j in np.unique(self.groups[i[ix]]):
                sub=ix[self.groups[i[ix]]==j];model=self.models[j]
                for u in range(0,len(sub),512):
                    b=sub[u:u+512];ii=i[b];mm=m[b]
                    if self.kind=='R1':p=model.predict_proba(design(self.c,ii,mm,True))[:,1]
                    else:p=model(*[torch.as_tensor(x) for x in inputs(self.c,ii,mm)]).sigmoid().numpy()
                    self.cache.update(zip(k[b].tolist(),np.clip(p.astype(float),1e-6,1-1e-6).tolist()))
        return np.fromiter((self.cache[int(x)] for x in k),float,len(k))
    def state(self,i,m,B):
        p=self.predict(i,m);z=logit(p);marg=np.zeros_like(m,float)
        r,a=np.nonzero(m)
        if len(r):
            base=logit(self.predict(i,empty(i)))
            marg[r,a]=logit(self.predict(i[r],np.eye(20,dtype=bool)[a]))-base[r]
        legal=self.c.available[i]&~m
        x=np.c_[self.c.initial[i],self.c.available[i],m,marg,(B-m.sum(1))/B,z].astype('f')
        return NS(i=i,m=m,p=p,z=z,x=x,legal=legal,B=B)
    def expand(self,t):
        r,a=np.nonzero(t.legal)
        m=t.m[r].copy();m[np.arange(len(r)),a]=1
        after=np.broadcast_to(t.z[:,None],t.m.shape).copy()
        after[r,a]=logit(self.predict(t.i[r],m))
        base=logit(self.predict(t.i,empty(t.i)))
        v=np.zeros_like(after)
        v[r,a]=logit(self.predict(t.i[r],np.eye(20,dtype=bool)[a]))-base[r]
        return after-t.z[:,None],v
    def targets(self,t):
        y=self.c.labels[t.i].astype(float)
        assert np.isin(y,[0,1]).all()
        d,v=self.expand(t)
        C,K,G=parts(t.z[:,None],d,y[:,None])
        err=np.max(abs(G-branch_gain(y[:,None],t.z[:,None],t.z[:,None]+d,1)))
        assert err<1e-9 and K.min()>=-1e-10
        return NS(**vars(t),d=d,v=v,C=C,K=K,G=G,y=y,err=err)
