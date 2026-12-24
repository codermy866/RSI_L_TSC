"""Fixed training masks, calibration set and acquisition policies for all readers."""
from .common import *
from rsi_tsc.replay import observed_features,random_states
from itertools import permutations
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.special import expit
import joblib,torch,sys
from torch import nn
from torch.nn import functional as F

def inputs(c,ids,m):
    av=c.available[ids]
    if (m&~av).any():raise ValueError('Attempted to reveal missing evidence')
    return (c.initial[ids],np.where(m[:,:,None],c.evidence[ids],0),av.astype(int)+m.astype(int))

def design(c,ids,m,identity):
    pooled=observed_features(c,ids,m)
    if not identity:return pooled
    age,ev,state=inputs(c,ids,m)
    return np.c_[pooled,ev.reshape(len(ids),-1),state==0,state==2]
class Neural(nn.Module):
    def __init__(self,attn):
        super().__init__()
        self.attn=attn
        self.register_buffer('mod',torch.tensor([0,1]+[2]*6+[3]*12))
        self.register_buffer('pos',torch.tensor([0]*8+list(range(1,13))))
        self.kind=nn.Embedding(4,128);self.slot=nn.Embedding(20,128)
        self.position=nn.Embedding(13,128,padding_idx=0);self.status=nn.Embedding(3,128)
        self.age=nn.Linear(2,128);self.project=nn.Linear(32,128,bias=False)
        if attn:
            self.layer=nn.TransformerEncoderLayer(128,4,256,.2,activation='gelu',batch_first=True,norm_first=True)
        else:
            self.layer=nn.Sequential(nn.Flatten(),nn.Linear(21*128,128),nn.GELU(),nn.Dropout(.2))
        self.head=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,1))
    def forward(self,age,ev,state):
        token=self.kind(self.mod)+self.slot(torch.arange(20,device=age.device))+self.position(self.pos)
        x=token+self.status(state)+self.project(torch.where((state==2).unsqueeze(2),ev,0.))
        x=torch.cat([self.age(age)[:,None],x],1)
        out=self.layer(x)
        return self.head(out[:,0] if self.attn else out).flatten()
def masks(c,ids,order):
    a=np.take_along_axis(c.available[ids],order,axis=1)
    m=np.zeros_like(a)
    np.put_along_axis(m,order,a&(np.cumsum(a,axis=1)<=4),axis=1)
    return m
def protocols(c,s,reader,seed):
    ids=s['discover']
    def score(order):
        m=masks(c,ids,np.tile(order,(len(ids),1)))
        p=reader.predict_proba(observed_features(c,ids,m))[:,1]
        return (-probability_loss(c.labels[ids],p,2)-.025*m.sum(1)).mean()
    fixed=max([np.concatenate([c.groups[j] for j in p]) for p in permutations(range(3))],key=score)
    rng=np.random.default_rng(seed)
    rand=np.array([rng.permutation(20) for i in c.ids])
    def batch(ids):
        av=c.available[ids]
        return {'initial_only':np.zeros_like(av),'fixed_order':masks(c,ids,np.tile(fixed,(len(ids),1))),'random':masks(c,ids,rand[ids]),'all_evidence':av}
    return batch,fixed
def fit_deep(c,ix,seen,seed,attn,w,device):
    torch.manual_seed(seed)
    model=Neural(attn).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.01)
    def tensors(i,m):
        return [torch.as_tensor(x,device=device) for x in inputs(c,i,m)]
    data=tensors(ix,seen)
    y=torch.tensor(c.labels[ix],device=device,dtype=torch.float)
    weight=torch.tensor(float(w),device=device)
    history=[]
    for epoch in range(20):
        total=0.
        for b in torch.randperm(len(ix),device=device).split(128):
            opt.zero_grad()
            loss=F.binary_cross_entropy_with_logits(model(*(x[b] for x in data)),y[b],pos_weight=weight)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step();total+=loss.detach()*len(b)
        history.append(float(total/len(ix)))
    assert np.isfinite(history).all()
    model.eval()
    @torch.no_grad()
    def predict(i,m):
        return np.concatenate([model(*tensors(i[k:k+256],m[k:k+256])).cpu().numpy() for k in range(0,len(i),256)])
    return model,predict,history
def run(path,h,c,s,device,pilot=False):
    seed=h['args']['seed'];site=h['args']['holdout']
    folder=work/('pilot' if pilot else 'readers')/f'{site}_{seed}'
    if (folder/'DONE').exists():return
    folder.mkdir(parents=True,exist_ok=True)
    rd=joblib.load(path/'reader.joblib')
    batch,order=protocols(c,s,rd,seed)
    ix,m=random_states(c,s['train'],6,16,seed)
    splits=['cal','confirm'] if pilot else ['cal','confirm','test']
    sets={k:batch(s[k]) for k in splits}
    outputs=[];logs=[]
    for name in ['R0','R1_pool','R1','R2','R3']:
        for w in [1,2]:
            label=f'{name}_{w}'
            if name.startswith('R0') or name.startswith('R1'):
                ident=name=='R1'
                model=make_pipeline(StandardScaler(),LogisticRegression(C=1. if name=='R0' else .001,max_iter=1000,class_weight=None if w==1 else {0:1.,1:2.}))
                model.fit(design(c,ix,m,ident),c.labels[ix])
                assert model[-1].n_iter_[0]<1000
                if name=='R0' and w==1:
                    np.testing.assert_allclose(model[-1].coef_,rd[-1].coef_,atol=1e-7)
                def pred(i,b):return model.decision_function(design(c,i,b,ident))
                hist=[int(model[-1].n_iter_[0])]
                joblib.dump(model,folder/(label+'.joblib'))
            else:
                model,pred,hist=fit_deep(c,ix,m,seed,name=='R3',w,device)
                torch.save(model.state_dict(),folder/(label+'.pt'))
            # A single unweighted Platt fit for each reader across all four cal policies.
            cal=s['cal']
            z=np.concatenate([pred(cal,q) for q in sets['cal'].values()])
            platt=LogisticRegression(C=1,max_iter=1000).fit(z[:,None],np.tile(c.labels[cal],4))
            logs.append(dict(reader=name,weight=w,slope=platt.coef_[0,0],intercept=platt.intercept_[0],training=hist))
            for split in splits[1:]:
                ids=s[split]
                for policy,vis in sets[split].items():
                    score=pred(ids,vis)
                    for scale,p in [('raw',expit(score)),('cal',platt.predict_proba(score[:,None])[:,1])]:
                        assert np.isfinite(p).all()
                        calls=vis.sum(1);y=c.labels[ids]
                        outputs.append(pd.DataFrame(dict(center=c.centers[ids],holdout=site,id=c.ids[ids],y=y,seed=seed,reader=name,weight=w,calibration=scale,split=split,policy=policy,p=p,calls=calls,utility=-probability_loss(y,p,2)-.025*calls)))
            print(site,seed,label,flush=True)
    df=pd.concat(outputs)
    assert not df.duplicated(['reader','weight','calibration','split','policy','id']).any()
    if not pilot:
        ref=df.query("reader=='R0' and weight==1 and calibration=='raw' and split=='test'").set_index(['policy','id']).p
        for row in map(json.loads,open(path/'traces.jsonl')):
            if row['scenario']=='original' and row['method'] in ['fixed_order','random']:
                assert np.isclose(ref[row['method'],row['patient_id']],row['probability'],atol=1e-6)
    df.to_csv(folder/'predictions.csv.gz',index=False)
    (folder/'fit.json').write_text(json.dumps(dict(order=order.tolist(),fits=logs)))
    (folder/'DONE').write_text('OK')
if __name__=='__main__':
    torch.set_num_threads(1)
    mode=sys.argv[1]
    if mode=='pilot':run(*next(folds()),'cuda',True)
    else:
        for i,args in enumerate(folds()):
            if i%2==int(mode):run(*args,'cuda')
