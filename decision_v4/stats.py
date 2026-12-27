from .tree import *
from sklearn.metrics import average_precision_score,roc_auc_score
import sys
keys=['mode','budget','condition','strict','price','method']
metrics=['utility','loss','calls','cost','planning','opps','replan','change','good','bad','missed','over','under','gain','stop','batch_ms']
def stat(df):
 y=df.y.to_numpy();p=df.p.to_numpy();d=df.pred.to_numpy()
 out=dict(auc=roc_auc_score(y,p),ap=average_precision_score(y,p),sens=d[y==1].mean(),spec=1-d[y==0].mean(),brier=((y-p)**2).mean(),ece=abs(np.bincount(np.minimum(9,(10*p).astype(int)),weights=y-p)).sum()/len(y))
 return out
def save(x,name):x.to_csv(D/(name+'.csv'),index=False)
def audit(vision=False):
 frames=[];gates=[];models=[];jobs=[];dev=[];events=[]
 for r in pd.read_csv(D/'plan.csv').itertuples():
  if not vision and r.mode=='vision':continue
  f=D/'private'/f'{r.mode}_{r.site}_{r.seed}_{r.budget}'
  rec=json.loads((f/'DONE').read_text());assert rec['hash']==file_sha256(f/'eval.parquet')
  tag=dict(mode=r.mode,budget=r.budget,center=r.site,seed=r.seed)
  jobs.append({**tag,**rec,'gpu':int((f/'device').read_text()),'status':'success'})
  df=pd.read_parquet(f/'eval.parquet')
  assert len(df)==rec['rows'] and np.isfinite(df[metrics]).all().all()
  assert np.allclose(df.utility,-df.loss-df.cost-df.planning) and np.allclose(df.loss,probability_loss(df.y,df.p,2))
  assert (df.calls<=r.budget).all() and df[df.strict].calls.eq(r.budget).all()
  assert df.groupby(['method','condition','strict','price']).size().eq(df.idx.nunique()).all()
  if r.budget>1:
   m=df.query("condition=='clean' and strict and price==0 and method in ['A2','Shuffled','Matched']")
   assert m.groupby('method').replan.sum().nunique()==1
   dev.append(pd.read_csv(f/'dev.csv').assign(**tag))
   models.append(pd.read_csv(f/'model.csv').assign(**tag))
   if r.mode=='main':
    e=pd.read_parquet(f/'events.parquet').assign(**tag)
    assert (e.left+e.depth==r.budget).all() and e.identified.all()
    events.append(e)
  if (f/'gates.csv').exists():
   g=pd.read_csv(f/'gates.csv');assert len(g)==36
   assert g.query("arm!='A4' and retained>0").lower.gt(0).all()
   gates.append(g.assign(**tag))
  frames.append(df.assign(**tag))
 ev=pd.concat(events,ignore_index=True)
 ev.to_parquet('results/replanning_events.parquet',index=False)
 save(pd.DataFrame(jobs),'tasks');save(pd.concat(dev),'development');save(pd.concat(models),'model')
 save(pd.concat(gates),'acceptance')
 print('events',len(ev),flush=True)
 q=ev.query("budget==4 and strict and method=='P1'").copy()
 q['error_bin']=pd.qcut(q.error,4,labels=False)
 for label in ['depth','error_bin','center']:
  save(q.groupby(label)[['error','change','delta','harmful','missed']].mean().reset_index(),'effect_'+label)
 df=pd.concat(frames,ignore_index=True);print('records',len(df),flush=True)
 save(df.groupby(keys+['seed','center'],as_index=False)[metrics].mean(),'by_seed_center')
 assert df.groupby(keys+['idx']).size().eq(3).all()
 a=df.groupby(keys+['center','idx','y'],as_index=False)[metrics+['p','pred']].mean()
 assert a.groupby(keys).size().eq(935).all()
 a.to_parquet(D/'private/patients.parquet',index=False)
 return a
def summarize(a):
 per=[];glob=[]
 for k,t in a.groupby(keys):
  tag=dict(zip(keys,k))
  glob.append({**tag,**stat(t),**t[metrics].mean().to_dict()})
  for s,g in t.groupby('center'):
   per.append({**tag,'center':s,**stat(g),**g[metrics].mean().to_dict()})
 c=pd.DataFrame(per)
 save(c,'center');save(pd.DataFrame(glob),'patient_equal')
 macro=c.groupby(keys,as_index=False).mean(numeric_only=True)
 for name in ['replan','change','good','bad','missed']:
  macro[name+'_rate']=macro[name]/macro.opps.replace(0,np.nan)
 save(macro,'macro');save(c.query("center!='wuda'").groupby(keys,as_index=False).mean(numeric_only=True),'without_wuda')
 seed=pd.read_csv(D/'by_seed_center.csv').groupby(keys+['seed'],as_index=False).mean(numeric_only=True)
 save(seed,'seeds')
 save(seed.groupby(keys,as_index=False).utility.std(),'stability')
 macro[keys+metrics[5:-1]].to_csv('results/replanning_regret.csv',index=False)
def boot(a):
 rng=np.random.default_rng(417)
 unique=a[['idx','y','center']].drop_duplicates().sort_values('idx')
 assert len(unique)==935
 W=np.zeros((2000,935))
 for (site,y),r in unique.groupby(['center','y']):
  W[:,r.idx]=rng.multinomial(len(r),np.full(len(r),1/len(r)),2000)/(5*sum(unique.center==site))
 rows=[]
 def compare(tag,l,r,d,primary=False):
  assert len(d)==935
  v=d.groupby('center').delta.mean();b=W@d.sort_values('idx').delta.to_numpy()
  lo,hi=np.quantile(b,[.025,.975]);mu=v.mean()
  rows.append(dict(**tag,method=l,reference=r,primary=primary,effect=mu,low=lo,high=hi,p=(1+sum(abs(b-mu)>=abs(mu)-1e-12))/2001,positive=(v>1e-10).sum(),without_wuda=v.drop('wuda').mean(),pooled=d.delta.mean(),**v.to_dict()))
 pair=pd.concat([pd.read_parquet(D/'private'/f'pair{i}.parquet') for i in range(15)])
 for strict,d in pair.groupby('strict'):
  compare(dict(mode='locked',budget=4,strict=strict,condition='clean',price=0),'Locked','M6_fixed',d.groupby(['idx','center'],as_index=False).delta.mean())
 for key,g in a.groupby(keys[:-1]):
  tag=dict(zip(keys[:-1],key))
  wide=g.pivot(index=['center','idx'],columns='method',values='utility')
  contrasts=[(m,'P0') for m in wide if m!='P0']+[(m,r) for m in ['A2','A5','Selected','A3'] for r in ['P1','Matched','Shuffled','A1','A2','A4','abs','wm','NoWM','mask','P6','focus','P2','P3'] if m!=r]
  for m,r in contrasts:
   if m in wide and r in wide:
    primary=key[:3]==('main',4,'clean') and key[4]==0 and (('strict' if key[3] else 'stop')+':'+m+'-'+r) in json.load(open('configs/v4/plan.json'))['primary']
    compare(tag,m,r,(wide[m]-wide[r]).rename('delta').reset_index(),primary)
 t=pd.DataFrame(rows);assert t.primary.sum()==5
 for _,ix in t.groupby('primary').groups.items():
  idx=t.loc[ix].sort_values('p').index;t.loc[idx,'holm']=np.minimum(1,np.maximum.accumulate(t.loc[idx,'p'].to_numpy()*np.arange(len(idx),0,-1)))
 save(t,'pairs');t.to_csv('results/adaptation_gap.csv',index=False)
if __name__=='__main__':
 a=audit('all' in sys.argv);summarize(a);boot(a)
