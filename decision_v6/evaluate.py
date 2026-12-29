from .train import *
def counters(t,p,seed):
 inp=given(t);v=predict6(p,inp)
 assert np.array_equal(v['Masked'],v['M1'])
 x=scaled(t.x,p['st']);net=p['M6'];zero=forward(net,np.c_[x,scaled(t.f,p['sf'])*0])
 f=scaled(t.f,p['sf']);mu=p['mu'].predict(x)
 def donor(ix):
  delta=forward(net,np.c_[x,f[ix]-mu])-zero
  return v['M1']+center(delta,t.L)
 groups=strata(t);fine=strata(t,True)
 v['Donor']=donor(partners(groups,len(x),seed))
 r=np.arange(len(t.i));eligible=np.zeros(len(r),bool)
 perms=[]
 for k in range(16):
  j=partners(fine,len(r),seed+811+k)
  assert np.array_equal(t.L,t.L[j]) and np.array_equal(t.m,t.m[j])
  eligible|=j!=r
  perms.append(choose(t,donor(j)))
 return v,np.stack(perms),eligible,groups
def evaluate(t,pack,meta,seed,name,path):
 assert np.all(t.L[np.arange(len(t.i)),t.default])
 tm=time.perf_counter()
 v,pm,ok,groups=counters(t,pack,seed)
 tm=time.perf_counter()-tm
 # Choices made before scorer accesses any outcomes.
 actions={k:choose(t,a) for k,a in v.items()}
 actions.update(M0=t.default,Permuted=pm)
 actions['Best']=actions[meta['best']]
 r=np.arange(len(t.i));i=actions['M6'];b=actions['M1']
 freq=np.zeros_like(t.u)
 for g in groups:
  freq[g]=np.bincount(i[g],minlength=t.L.shape[1])/len(g)
 assert np.allclose(freq.sum(0),np.bincount(i,minlength=t.L.shape[1]))
 assert (freq[~t.L]==0).all()
 n=len(t.i);prices=.025*t.a.shape[1]
 y=t.y;pre=probability_loss(y,t.p,2)
 oracle=np.where(t.L,t.u,-np.inf).argmax(1);actions['Oracle']=oracle
 top_u=t.u[r,oracle];delta=t.u[r,i]-t.u[r,b]
 rows=[]
 for k,a in actions.items():
  a=np.atleast_2d(a);assert t.L[r,a].all()
  gross=t.u[r,a].mean(0);prob=t.after[r,a].mean(0)
  rows.append(pd.DataFrame(dict(idx=t.i,point=t.k,method=k,choice=a[0],p=prob,gross=gross,utility=gross-prices-pre,regret=top_u-gross,change=(a!=b).mean(0))))
 gross=(freq*np.nan_to_num(t.u)).sum(1)
 rows.append(pd.DataFrame(dict(idx=t.i,point=t.k,method='Relocated',choice=-1,p=(freq*np.nan_to_num(t.after)).sum(1),gross=gross,utility=gross-pre-prices,regret=top_u-gross,change=1-freq[r,b])))
 df=pd.concat(rows);df['y']=np.tile(y,len(rows));df['cost']=prices
 assert np.isfinite(df.utility).all() and df.regret.min()>-1e-8
 df.to_parquet(path/'eval.parquet',index=False)
 margin=np.sort(np.where(t.L,t.u,-np.inf))[:,-1]-np.sort(np.where(t.L,t.u,-np.inf))[:,-2]
 # Fit additive service and patient effects on the observed edges by alternating least squares.
 a0=np.nanmean(t.u,axis=1);res=center(t.u,t.L)
 for _ in range(40):
  col=(res*t.L).sum(0)/t.L.sum(0).clip(1)
  res=center(res-col,t.L)
  if np.abs(col).max()<1e-7:break
 pd.DataFrame(dict(idx=t.i,point=t.k,n=t.L.sum(1),available=t.L@np.arange(1,t.L.shape[1]+1),clinical=t.x[:,2]+2*t.x[:,3],eligible=ok,base=t.p,
   positive=delta.clip(0),negative=delta.clip(max=0),improve=delta>1e-8,harm=delta< -1e-8,margin=margin,
   interaction=(res**2).sum(1)/t.L.sum(1),heterogeneity=np.nanvar(t.u,axis=1),max_gain=top_u,avg=a0,
   diff=np.where(t.L,t.u,np.nan)[r,i]-t.u[r,b])).to_parquet(path/'case.parquet',index=False)
 # Pair diagnostic under exactly shared support.
 js,aa,bb=samples(t,seed+1001,16);ok2=js!=r
 def g(x):return exchange(x,r,js,aa,bb)[ok2]
 truth=g(t.u);nz=abs(truth)>1e-8
 stats=[]
 for k,u in v.items():
  q=g(u)
  stats.append(dict(method=k,n=len(q),mae=abs(q-truth).mean(),rmse=np.sqrt(((q-truth)**2).mean()),direction=((q[nz]>0)==(truth[nz]>0)).mean(),abs_gap=abs(truth).mean()))
 pd.DataFrame(stats).to_csv(path/'exchange.csv',index=False)
 # Separate, zero-increment STOP. Use anchored absolute scores, never pure exchange contrasts.
 pricesets=[]
 for k in ['M1','Absolute','M6','Oracle']:
  raw=v[k] if k in v else t.u
  for fee in [*protocol['costs'],'heterogeneous']:
   price=np.array([.005,.01]+[.035]*6+[.05]*12) if isinstance(fee,str) else np.full(20,fee)
   cost=price[t.a].sum(1);a=choose(t,raw-cost)
   go=raw[r,a]>cost[a];act=cost[a]*go
   pricesets.append(dict(method=k,price=fee,utility=(go*t.u[r,a]-act-pre).mean(),calls=go.mean()*t.a.shape[1],cost=act.mean(),stop=1-go.mean()))
 pd.DataFrame(pricesets).to_csv(path/'cost.csv',index=False)
 # Measure the vectorized scorer, excluding reader replay and construction of counterfactual tables.
 p=given(t);st=time.perf_counter()
 for _ in range(5):
  h=forward(pack['M6'],np.c_[ scaled(t.x,pack['st']),scaled(t.f,pack['sf'])])
  choose(t,h)
 elapsed=(time.perf_counter()-st)/5
 (path/'DONE').write_text(json.dumps(dict(states=n,actions=int(t.L.sum()),elapsed_s=tm,score_s=elapsed,sha=file_sha256(path/'eval.parquet'))))
def external(site,seed,t,dest):
 # Restrict both domains to OCT response and OCT menu; do not invent colposcopy.
 src=subset(t,np.ones(len(t.i),bool));src.L[:,:5]=False;src.x[:,2:10]=0
 e,y=reader(site,seed,True)
 test=states(e,e.s['test'],'E1');test.x[:,2:10]=0;test.site=e.c.centers[test.i]
 test.default=test.L.argmax(1)
 src.f=src.f[:,:33];test.f=test.f[:,:33]
 pack=restore(learn(src,seed),src)
 # values masked except OCT. scores frozen before external labels are used
 v=predict6(pack,test);act={k:choose(test,z) for k,z in v.items()};act['M0']=test.default
 test.after=replay(e,test);test.y=y[test.i];test.u=outcomes(test)
 r=np.arange(len(test.i));rows=[]
 for k,j in act.items():
  rows.append(pd.DataFrame(dict(site=test.site,idx=test.i,method=k,utility=-probability_loss(test.y,test.after[r,j],2)-.025)))
 pd.concat(rows).groupby(['site','idx','method'],as_index=False).utility.mean().to_parquet(dest/'outside.parquet')
def one(site,seed,smoke=False):
 f=P/'smoke' if smoke else folder(site,seed)
 c,s,d=load(site,seed)
 for name in protocol['conditions']:
  path=f/name;path.mkdir(exist_ok=True)
  if (path/'DONE').exists() and (smoke or name!='A1' or (path/'outside.parquet').exists()):continue
  t=prepare(f/(name+'.npz'));test=subset(t,np.isin(t.i,s['discover' if smoke else 'test']))
  pack=torch.load(f/(name+'.pt'),weights_only=False,map_location='cuda')
  meta=json.loads((f/(name+'.lock')).read_text())
  if not (path/'DONE').exists():evaluate(test,pack,meta,seed,name,path)
  if name=='A1' and not smoke:external(site,seed,subset(t,np.isin(t.i,s['train'])),path)
  print(site,seed,name,flush=True)
if __name__=='__main__':
 if sys.argv[1]=='smoke':one('enshi',17,True)
 else:
  for j,(s,k) in enumerate(itertools.product(sites,spec['seeds'])):
   if j%2==int(sys.argv[1]):one(s,k)
