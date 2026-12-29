from decision_v3.data import *
from sklearn.model_selection import train_test_split
import itertools,sys,time
R=Path('results/v7');P=R/'private';v6=Path(os.environ['R6'])
spec=json.loads(Path('configs/v7/protocol.json').read_text())
pairs=list(itertools.combinations(sites,2))
arms=['OCT','Colpo','STOP']
def fit(c,ids,seed):
 ii,m=random_states(c,ids,6,16,seed)
 scaler=StandardScaler()
 x=scaler.fit_transform(design(c,ii,m,True).astype(float))
 X=torch.tensor(np.c_[x,np.ones(len(x))],device='cuda')
 y=torch.tensor(c.labels[ii],device='cuda',dtype=torch.float64)
 w=torch.zeros(X.size(1),device='cuda',dtype=torch.float64,requires_grad=True)
 opt=torch.optim.LBFGS([w],max_iter=300,line_search_fn='strong_wolfe',tolerance_change=1e-11)
 def closure():
  opt.zero_grad()
  loss=torch.nn.functional.binary_cross_entropy_with_logits(X@w,y,reduction='sum')+500*w[:-1].square().sum()
  loss.backward()
  return loss
 opt.step(closure);closure()
 err=w.grad.abs().max().item()
 assert err<.01,err
 a=w.detach().cpu().numpy()
 def predict(i,m):
  return scaler.transform(design(c,i,m,True).astype(float))@a[:-1]+a[-1]
 return predict,err
def paths(c,ids,predict):
 masks=[(k,) for k in range(8,20)]+list(itertools.combinations(range(8,20),2))+list(itertools.product(range(2,5),range(8,20)))
 m=empty(masks)
 for j,t in enumerate(masks):m[j,list(t)]=1
 out=[]
 for ix in np.array_split(ids,1+len(ids)//40):
  out.append(predict(np.repeat(ix,len(m)),np.tile(m,(len(ix),1))).reshape(len(ix),-1))
 return np.concatenate(out)
def job(a,b,seed):
 f=P/f'{a}-{b}-{seed}.npz'
 if f.exists():
  with np.load(f) as d:assert np.isfinite(d['p']).all()
  return
 start=time.time()
 c,s,_=load(a,seed)
 test=np.flatnonzero(np.isin(c.centers,[a,b]))
 src=np.flatnonzero(~np.isin(c.centers,[a,b]))
 tr,cal=train_test_split(src,test_size=.2,random_state=seed,stratify=c.centers[src])
 assert len(set(tr)|set(cal)|set(test))==935
 predict,err=fit(c,tr,seed)
 z=paths(c,np.r_[cal,test],predict)
 # One source patient has total calibration weight 1; masks sampled as uniform before, OCT, colpo.
 wt=np.repeat(np.r_[np.full(12,1/36),np.full(66,1/198),np.full(36,1/108)][None,:],len(cal),0)
 pl=LogisticRegression(C=1).fit(z[:len(cal)].reshape(-1,1),np.repeat(c.labels[cal],114),sample_weight=wt.ravel())
 p=np.stack([expit(z),expit(pl.coef_.item()*z+pl.intercept_.item())])
 assert np.isfinite(p).all()
 tmp=f.with_suffix('.tmp.npz')
 np.savez(tmp,p=p,ids=np.r_[cal,test],n=len(cal),err=err,seconds=time.time()-start,gpu=os.getenv('CUDA_VISIBLE_DEVICES'))
 tmp.replace(f);print(a,b,seed,err,time.time()-start,flush=True)
if __name__=='__main__':
 for j,(a,b) in enumerate(pairs):
  if j%2==int(sys.argv[1]):
   for seed in spec['seeds']:job(a,b,seed)
