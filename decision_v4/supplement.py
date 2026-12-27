from .evolve import *
import sys
from sklearn.metrics import roc_auc_score

def one(site,seed):
 f=D/'private'/f'main_{site}_{seed}_4'
 e,w,y=setup(site,seed,4)
 ids=e.s['test']
 packs,rad,hist,chosen=torch.load(f/'frozen.pt',weights_only=False,map_location='cuda')
 tr=build(e,w,ids,4,fan=3)
 a=methods(estimates4(packs,tr),rad)
 score(tr,y)
 err=a['pair']-diff(targets(tr));ix=np.concatenate([h.i for h in tr.levels])
 nonsame=np.abs(diff(targets(tr))[:,1])>1e-8
 truth=diff(targets(tr))[nonsame,1]
 std=a['sd'][nonsame,1]
 matched=np.mean([err[ix==j].max()<=rad for j in ids])
 # Common frozen predictions. Reprice service invocations post hoc without fitting.
 rec=[]
 for method in ['P0','P1','A2','A5']:
  sc=a[method] if method!='A5' else steps(hist['A5'][1],tr,a['A2'])
  df,logs,sched=run(tr,sc,False,events=True)
  # STOP terminates the suffix. Include differences of all adopted actions.
  contrib=pd.concat(logs).groupby('idx').actual.sum()
  root=-probability_loss(y[ids],tr.init,2)-.1
  assert np.max(abs(contrib.loc[ids].values+root-df.utility.to_numpy()))<1e-9
  for c in [0,.005,.010,.015,.020,.025,.050,.1]:
   rec.append(dict(method=method,price=c,utility=(-df.loss-c*df.calls).mean(),calls=df.calls.mean()))
 pd.DataFrame(rec).assign(center=site,seed=seed).to_csv(f/'service_cost.csv',index=False)
 # M1 provides predictions without any M5 transition model.
 source=next(priv.glob(f'{site}_{seed}_R1_B4_*'))
 direct=torch.load(source/'M1.pt',weights_only=False,map_location='cuda')
 class Direct:
  def scores(self,x):return direct.scores(x)
  def raw(self,x):return torch.zeros((len(x),200),device='cuda')
  def q(self,x):return torch.zeros(len(x),device='cuda')
 def tree(i):return build(e,Direct(),i,4,fan=3)
 train=score(tree(e.s['train']),y);pack=learn(train,seed)
 tick=time.perf_counter();te=tree(ids);v=apply(pack,te);cost=time.perf_counter()-tick
 score(te,y)
 direct_rows=[]
 for strict in [True,False]:
  for m,ss in [('DirectPair',v),('DirectAlways',a['P1']),('DirectNever',a['P0'])]:
   d=run(te,ss,strict)[0];direct_rows.append(d.assign(strict=strict,method=m))
 pd.concat(direct_rows).assign(center=site,seed=seed).to_parquet(f/'direct.parquet')
 # Live batch reads only the action taken and does not evaluate a counterfactual.
 for repeat in range(4):
  e.cache={};start=time.perf_counter();m=empty(ids);row=np.arange(len(ids))
  for j in range(4):
   t=e.state(ids,m,4);b=top(w(t),t.legal,1);m[row,b[:,0]]=True
  p=e.predict(ids,m);elapsed=time.perf_counter()-start
 assert np.allclose(p,run(tr,a['P1'],True)[0].p)
 pd.DataFrame([dict(center=site,seed=seed,coverage=matched,threshold=rad,n=len(ids),sd_auc=roc_auc_score(truth<0,std),mae=abs(err).mean(),live_ms=1000*elapsed,tree_ms=1000*cost)]).to_csv(f/'extra.csv',index=False)
if __name__=='__main__':
 for j,(s,k) in enumerate((s,k) for s in sites for k in cfg['seeds']):
  if j%2==int(sys.argv[1]) and not (D/'private'/f'main_{s}_{k}_4/extra.csv').exists():
   one(s,k);print(j,flush=True)
