from .bank import *
from scipy.stats import norm
from sklearn.model_selection import KFold
B=spec['bootstrap']
cost=np.array([spec['price']]*2+[0])
rng=np.random.default_rng(710)
def net(y,p,metric='weighted'):
 loss=(p-y[:,None])**2 if metric=='brier' else probability_loss(y[:,None],p,2 if metric=='weighted' else 1)
 before=loss[:,:12].mean(1)
 return np.column_stack([before-loss[:,12:78].mean(1),before-loss[:,78:].mean(1),before*0])-cost
def save(rows,k):
 df=pd.DataFrame(rows);df.to_csv(R/(k+'.csv'),index=False);return df
def ci(x):
 l,h=np.quantile(x[1:],[.025,.975])
 return dict(estimate=x[0],low=l,high=h)
def policy(q,site):
 return np.stack([q[site==s].mean(0) for s in np.unique(site)]).mean(0)
def evaluate(q,source,wt=None):
 # One independent bootstrap unit per patient. Fix overlap weights and fold identities.
 n=len(q);w=np.ones(n) if wt is None else wt
 W=np.vstack([np.ones(n),rng.multinomial(n,np.ones(n)/n,B)])
 total=W@q
 adj=W*w
 adj/=adj.sum(1,keepdims=True)
 v=adj@q
 gain=np.zeros(len(W))
 for _,ix in KFold(5,shuffle=True,random_state=701).split(q):
  choice=(total-W[:,ix]@q[ix]).argmax(1)
  gain+=((adj[:,ix]@q[ix])[np.arange(len(W)),choice])
 return v,gain-v[:,source]
def weights(c,aa,bb):
 def strata(ix):
  return 3*c.labels[ix].astype(int)+np.where(c.initial[ix,1]==0,2,(c.initial[ix,0]>=0).astype(int))
 h,k=strata(aa),strata(bb)
 a,b=[np.bincount(z,minlength=6) for z in [h,k]]
 return b[h]/(a+b)[h],a[k]/(a+b)[k]
def holm(p):
 p=np.array(p);i=p.argsort();v=np.zeros(len(p));v[i]=np.minimum(1,np.maximum.accumulate(p[i]*np.arange(len(p),0,-1)));return v
def test(x):
 return (1+np.sum(x[1:]-x[0]>=x[0]-spec['minimum']))/(B+1)
def add_contrasts(rows,key,mode,adj,vs):
 for i,j in itertools.combinations(range(3),2):
  x,y=[v[:,i]-v[:,j] for v in vs]
  for side,z in zip(['first','second','first_minus_second'],[x,y,x-y]):
   rows.append(dict(pair=key,reader=mode,adjusted=adj,contrast=arms[i]+'-'+arms[j],side=side,**ci(z)))
def main():
 loco={}; contrasts=[]; services=[];relative=[];regrets=[];jobs=[];common=[];reversals=[];tests=[];stats=[];clinical=[]
 metrics=['weighted','log','brier']
 def record(tag,v):
  for j,a in enumerate(arms):
   services.append(dict(**tag,arm=a,gross=v[0,j]+cost[j],**ci(v[:,j])))
  for j,k in itertools.combinations(range(3),2):
   relative.append(dict(**tag,contrast=arms[j]+'-'+arms[k],**ci(v[:,j]-v[:,k])))
 for site in sites:
  raw=[];source=[]
  for seed in spec['seeds']:
   c,s,_=load(site,seed)
   with np.load(v6/'private'/f'{site}_{seed}/A1.npz') as d:
    i=d['i'][::12];p=d['p'].reshape(-1,12);a=d['after'].reshape(-1,12,17)
    assert np.array_equal(d['i'],i.repeat(12)) and np.array_equal(d['y'],c.labels[d['i']])
    assert np.isfinite(a[:,:,2:5]).all() and (np.isfinite(a[:,:,5:]).sum(2)==11).all()
    octs=a[:,:,5:];o=octs[np.isfinite(octs)].reshape(len(i),12,11)
    assert np.allclose(o.reshape(len(i),-1).mean(1),np.nanmean(octs,(1,2)))
    oi,oj=np.triu_indices(12,1)
    assert np.allclose(octs[:,oi,oj],octs[:,oj,oi])
    prob=np.c_[p,octs[:,oi,oj],a[:,:,2:5].reshape(len(i),36)]
    ids=np.sort(s['test']);loc=np.argsort(i)[np.searchsorted(np.sort(i),ids)]
    assert np.array_equal(i[loc],ids)
    for j,m in enumerate(['HPV','TCT']):
     ok=np.isfinite(a[loc,0,j]);y=c.labels[ids[ok],None]
     value=(probability_loss(y,p[loc[ok]],2)-probability_loss(y,a[loc[ok],:,j],2)).mean()
     clinical.append(dict(site=site,seed=seed,arm=m,n=ok.sum(),gross=value,net=value-cost[0]))
    raw.append(prob[loc])
    tr=np.isin(i,s['train'])
    source.append(policy(net(c.labels[i[tr]],prob[tr]),c.centers[i[tr]]))
  src=np.mean(source,0).argmax()
  for metric in metrics:
   q=np.mean([net(c.labels[ids],p,metric) for p in raw],0)
   v,g=evaluate(q,src)
   tag=dict(site=site,reader='LOCO',metric=metric,n=len(ids))
   record(tag,v)
   if metric=='weighted':
    loco[site]=q
    stats.append((v,g,len(ids)))
    regrets.append(dict(**tag,source=arms[src],**ci(g)))
 for label,ix in [('macro',range(5)),('pooled',range(5)),('no_wuda',[0,1,2,4])]:
  w=[stats[j][2] if label=='pooled' else 1 for j in ix]
  v,g=[np.average([stats[j][k] for j in ix],axis=0,weights=w) for k in [0,1]]
  tag=dict(site=label,reader='LOCO',metric='weighted',n=sum(stats[j][2] for j in ix))
  record(tag,v);regrets.append(dict(**tag,source='per_fold',**ci(g)))
 for a,b in pairs:
  key=a+'-'+b;ids=[np.flatnonzero(c.centers==z) for z in (a,b)]
  ww=weights(c,*ids)
  bank=[];prior=[]
  for seed in spec['seeds']:
   with np.load(P/f'{key}-{seed}.npz') as d:
    n=int(d['n']);cal=d['ids'][:n];testids=d['ids'][n:]
    assert not set(cal)&set(testids) and set(testids)==set(np.concatenate(ids))
    jobs.append(dict(pair=key,seed=seed,ncal=n,seconds=float(d['seconds']),gpu=str(d['gpu']),error=float(d['err'])))
    bank.append([net(c.labels[testids],p[n:]) for p in d['p']])
    prior.append([policy(net(c.labels[cal],p[:n]),c.centers[cal]) for p in d['p']])
  # Case-mix-only control on the original LOCO readers, no additional model fitting.
  for adj in [False,True]:
   vs=[]
   for z,w in zip([a,b],ww):
    q=loco[z];N=len(q)
    W=np.vstack([np.ones(N),np.random.default_rng(701+sites.index(z)).multinomial(N,np.ones(N)/N,B)])
    if adj:W*=w
    vs.append((W@q)/W.sum(1,keepdims=True))
   add_contrasts(contrasts,key,'LOCO',adj,vs)
  for j,mode in enumerate(['shared','calibrated']):
   src=np.mean(prior,0)[j].argmax()
   for adj in [False,True]:
    vs=[];good=True
    for z,ii,w in zip([a,b],ids,ww):
     q=np.mean(bank,0)[j,np.searchsorted(testids,ii)]
     if not adj:w=np.ones_like(w)
     v,g=evaluate(q,src,w);vs.append(v)
     ess=w.sum()**2/(w@w);support=(w>0).mean()
     ok=ess>=30 and support>=.7;good&=ok
     tag=dict(pair=key,site=z,reader=mode,adjusted=adj,ess=ess,support=support)
     for h,m in enumerate(arms):common.append(dict(**tag,arm=m,**ci(v[:,h])))
     regrets.append(dict(**tag,source=arms[src],**ci(g)))
     if adj and j==1:regrets[-1]["_g"]=g
    add_contrasts(contrasts,key,mode,adj,vs)
    i,l=[v[0].argmax() for v in vs]
    margins=[v[:,h]-v[:,k] for v,h in zip(vs,[i,l]) for k in range(3) if k!=h]
    rev=i!=l
    reversals.append(dict(pair=key,reader=mode,adjusted=adj,left=arms[i],right=arms[l],different=rev,min_margin=min(x[0] for x in margins),eligible=good))
    if adj and j==1:
     for z,r in zip([a,b],regrets[-2:]):
      x=r.pop('_g')
      tests.append(dict(pair=key,hypothesis=z,eligible=good,p=test(x),se=x[1:].std(),**ci(x)))
     x=np.min(margins,0)
     tests.append(dict(pair=key,hypothesis='reversal',eligible=good,p=min(1,6*max(map(test,margins))) if rev else 1,se=x[1:].std(),**ci(x)))
 for data,k in [(services,'service_value'),(relative,'relative_advantage'),(jobs,'jobs'),(common,'common_reader'),(reversals,'rank_reversal'),(regrets,'transfer_regret'),(clinical,'clinical')]:save(data,k)
 save(contrasts,'pair_contrasts')
 t=pd.DataFrame(tests);assert len(t)==30
 t['holm']=holm(t.p)
 t['mde']=.01+(norm.ppf(1-.05/30)+norm.ppf(.8))*t.se
 t['sample_multiplier_for_002']=((t.mde-.01)/.01)**2
 t.loc[(t.se<1e-10)|(t.hypothesis=='reversal'),['mde','sample_multiplier_for_002']]=np.nan
 t.to_csv(R/'gate.csv',index=False)
 success=t.eligible&(t.holm<.05)&(t.estimate>.01)
 decision='SUPPORTED' if success.any() else 'INCONCLUSIVE'
 if not success.any() and t.eligible.all() and (t.estimate+norm.ppf(1-.05/30)*t.se<.01).all():decision='REFUTED'
 (R/'decision').write_text(decision+'\n')
 print(decision)
if __name__=='__main__':main()
