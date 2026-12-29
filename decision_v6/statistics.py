from .model import *
from sklearn.metrics import roc_auc_score,average_precision_score
def save(a,name):a.to_csv(R/(name+'.csv'),index=False)
def read(name):return pd.read_csv(R/(name+'.csv'))
def met(x):
 y=x.y.to_numpy();p=x.p.to_numpy()
 return dict(n=len(x),auroc=roc_auc_score(y,p) if len(np.unique(y))>1 else np.nan,auprc=average_precision_score(y,p) if y.sum() else np.nan,brier=((p-y)**2).mean(),**x[['utility','loss','gross','regret','change','cost']].mean().to_dict())
def collect():
 tables={};allrows=[];effects=[];heat=[];cor=[];mix=[];jobs=[];outs=[];moves=[]
 for site,seed in itertools.product(sites,spec['seeds']):
  f=folder(site,seed)
  c,s,d=load(site,seed)
  for name in protocol['conditions']:
   path=f/name;meta=json.load(open(f/(name+'.lock')));done=json.load(open(path/'DONE'))
   assert done['sha']==file_sha256(path/'eval.parquet')
   tag=dict(site=site,seed=seed,condition=name)
   jobs.append({**tag,**done,**meta,'status':'success'})
   for k in ['exchange','cost']:tables.setdefault(k,[]).append(pd.read_csv(path/(k+'.csv')).assign(**tag))
   ev=pd.read_parquet(path/'eval.parquet');assert not ev.duplicated(['idx','point','method']).any()
   ids=s['test'];ids=ids[c.available[ids,0]] if name=='B1' else ids
   assert set(ids)==set(ev.idx) and np.array_equal(ev.y,c.labels[ev.idx])
   assert ev.groupby(['method','idx']).size().eq(1 if name.startswith('D') else 12).all()
   assert ev.method.nunique()==16 and np.isfinite(ev.utility).all() and np.allclose(ev.cost,.05 if name in ['A2','A4','D4'] else .025)
   plain=ev[~ev.method.isin(['Permuted','Relocated'])]
   assert np.allclose(plain.utility,-probability_loss(plain.y.to_numpy(),plain.p.to_numpy(),2)-plain.cost)
   ev['loss']=-ev.utility-ev.cost
   assert np.allclose(ev.query("method=='M1'").utility,ev.query("method=='Masked'").utility)
   allrows.append(ev.groupby(['method','idx','y'],as_index=False)[['utility','gross','loss','change','cost','p','regret']].mean().assign(**tag))
   g=pd.read_parquet(path/'case.parquet')
   assert len(g)==done['states'] and g.n.sum()==done['actions']
   effects.append(g.groupby('idx',as_index=False).mean(numeric_only=True).assign(**tag))
   if name!='A1':continue
   o=pd.read_parquet(path/'outside.parquet');outs.append(o.assign(model=site,seed=seed))
   raw=prepare(f/'A1.npz');t=subset(raw,np.isin(raw.i,ids))
   assert set(t.i)==set(ids)
   m=ev[ev.method=='M6'];assert np.array_equal(t.i,m.idx)
   pred=m.choice.to_numpy()
   for method,grp in ev.groupby('method'):
    if method in ['Relocated','Permuted']:continue
    act=grp.choice.to_numpy()
    assert t.L[np.arange(len(act)),act].all()
    assert np.allclose(-probability_loss(t.y,grp.p.to_numpy(),2)-.025,grp.utility)
    for h,a in enumerate(slots):
     mix.append(dict(**tag,method=method,action=c.slots[a],rate=np.mean(act==h)))
   # Factual service matrix, only finite cells, retain privately for joint relocation bootstrap.
   np.savez_compressed(path/'reloc.npz',id=t.i,k=t.k,L=t.L,u=np.nan_to_num(t.u),pred=pred)
   for point in np.unique(t.k):
    b=t.k==point
    for j,a in enumerate(slots):
     h=b&t.L[:,j]
     if h.any():heat.append(dict(**tag,point=int(point-7),service=c.slots[a],n=h.sum(),gross=t.u[h,j].mean(),sd=t.u[h,j].std(),net=t.u[h,j].mean()-.025))
   cor.append(pd.DataFrame(t.u,columns=np.array(c.slots)[slots]).corr().to_numpy())
   diff=np.nanmean(t.u[:,5:],1)-np.nanmean(t.u[:,2:5],1)
   moves.append(pd.DataFrame(dict(idx=t.i,diff=diff,oct_win=(np.nanmax(t.u[:,5:],1)>np.nanmax(t.u[:,2:5],1)),winner=slots[np.nanargmax(t.u,1)])).groupby('idx',as_index=False).agg(diff=('diff','mean'),oct_win=('oct_win','mean'),distinct=('winner','nunique')).assign(**tag))
 save(pd.DataFrame(jobs),'tasks');save(pd.DataFrame(heat),'heat');save(pd.DataFrame(mix),'selection')
 names=np.array(c.slots)[slots]
 pd.DataFrame(np.nanmean(cor,0),index=names,columns=names).to_csv(R/'correlation.csv')
 for k,v in tables.items():save(pd.concat(v),k)
 patient=pd.concat(allrows);patient.to_parquet(P/'patients.parquet')
 g=pd.concat(effects);g.to_parquet(P/'effects.parquet')
 save(g.groupby(['condition','site'],as_index=False).mean(numeric_only=True).drop(columns=['idx','seed']),'interaction')
 q=pd.concat(moves).groupby(['site','idx'],as_index=False).mean(numeric_only=True);q.to_parquet(P/'oct_difference.parquet')
 save(q.groupby('site').agg(mean=('diff','mean'),sd=('diff','std'),oct_win=('oct_win','mean'),distinct=('distinct','mean')).reset_index(),'crossmodality')
 extdf=pd.concat(outs).groupby(['site','idx','method'],as_index=False).utility.mean()
 assert extdf.idx.nunique()==927
 extdf.to_parquet(P/'outside.parquet')
 save(extdf.groupby(['site','method'],as_index=False).utility.mean(),'outside')
def relocation(site,ids,W):
 # Re-estimate action frequencies in each resampled patient cohort, sharing draws over all points and seeds.
 ans=np.zeros(len(W));index={int(i):j for j,i in enumerate(ids)}
 for seed in spec['seeds']:
  with np.load(folder(site,seed)/'A1/reloc.npz') as ar:
   t=NS(i=ar['id'],m=ar['k'][:,None],L=ar['L']);u=ar['u'];sel=ar['pred']
  for g in strata(t):
   ix=[index[int(i)] for i in t.i[g]]
   q=W[:,ix];n=q.sum(1).clip(1)
   choices=np.eye(17)[sel[g]]
   ans+=((q@choices)*(q@u[g])).sum(1)/n/36/len(ids)
 return ans
def summarize():
 a=pd.read_parquet(P/'patients.parquet');keys=['condition','method']
 assert a.groupby(keys+['idx']).size().eq(3).all()
 x=a.groupby(keys+['site','idx','y'],as_index=False).mean(numeric_only=True)
 per=[];forest=[];globalrows=[];pairs=[];rng=np.random.default_rng(206)
 for (k,m),g in x.groupby(keys):
  tag=dict(condition=k,method=m);globalrows.append({**tag,**met(g)})
  for site,df in g.groupby('site'):per.append(dict(**tag,site=site,**met(df)))
 c=pd.DataFrame(per);save(c,'center');save(pd.DataFrame(globalrows),'pooled')
 seed=a.groupby(keys+['site','seed'],as_index=False).utility.mean().groupby(keys+['seed'],as_index=False).utility.mean();save(seed,'seed')
 save(c.drop(columns='n').groupby(keys,as_index=False).mean(numeric_only=True).merge(seed.groupby(keys).utility.std().rename('seed_sd').reset_index(),on=keys),'macro')
 for name,g in x.groupby('condition'):
  scores=[];others=[];weights=[]
  for site in sites:
   df=g[g.site==site].pivot(index=['idx','y'],columns='method',values='utility')
   ids=df.index.get_level_values('idx');y=df.index.get_level_values('y').to_numpy()
   W=np.ones((2001,len(df)))
   for label in [0,1]:
    h=y==label
    if h.sum():W[1:,h]=rng.multinomial(h.sum(),np.ones(h.sum())/h.sum(),2000)
   v=W@df.to_numpy()/len(df)
   if name=='A1':
    j=df.columns.get_loc('Relocated')
    # Main contrasts use utility relative to M6, so common pre-query losses cancel.
    b=g[(g.site==site)&(g.method=='M6')].set_index('idx').loc[ids]
    alt=relocation(site,ids,W)+W@(b.utility-b.gross).to_numpy()/len(df)
    assert abs(alt[0]-v[0,j])<1e-7
    v[:,j]=alt
   scores.append(v);weights.append(len(df))
  v=np.stack(scores)
  for j,m in enumerate(df.columns):
   if m=='M6':continue
   z=v[:,:,df.columns.get_loc('M6')]-v[:,:,j];q=z.mean(0);mu=q[0];b=q[1:]
   if name=="A1" and m in protocol["primary_contrasts"]:
    for site,row in zip(sites,z):
     l,h=np.quantile(row[1:],[.025,.975]);forest.append(dict(site=site,reference=m,estimate=row[0],low=l,high=h))
   lo,hi=np.quantile(b,[.025,.975])
   pairs.append(dict(condition=name,reference=m,primary=name=='A1' and m in protocol['primary_contrasts'],estimate=mu,low=lo,high=hi,p=(1+sum(abs(b-mu)>=abs(mu)-1e-12))/2001,positive=sum(z[:,0]>1e-9),pooled=np.average(z[:,0],weights=weights),without_wuda=np.delete(z[:,0],sites.index('wuda')).mean(),**dict(zip(sites,z[:,0]))))
 save(pd.DataFrame(forest),'forest')
 t=pd.DataFrame(pairs);assert t.primary.sum()==4
 for _,g in t.groupby('primary'):
  ix=g.sort_values('p').index;t.loc[ix,'holm']=np.minimum(1,np.maximum.accumulate(t.loc[ix,'p'].values*np.arange(len(ix),0,-1)))
 save(t,'paired');print(t[t.primary].round(5).to_string(index=False))
if __name__=='__main__':collect();summarize()
