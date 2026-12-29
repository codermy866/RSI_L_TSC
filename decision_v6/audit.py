from decision_v5.study import *
from collections import Counter
R=Path(os.environ['R6']);P=R/'private';ext=Path('../RSI_L_TSC/research/data/real/outside.jsonl')
def scan():
 return np.concatenate([np.load(Path('../RSI_L_TSC_v4/results/v4/private')/f'scan{k}.npy') for k in range(0,935,40)])
def run():
 frames=[];patterns=[];menus=[];roles=[]
 for site,seed in itertools.product(sites,spec['seeds']):
  c,s,d=load(site,seed);i=s['test']
  f=root/'private'/f'{site}_{seed}_fixed_4_2'
  assert json.load(open(f/'DONE'))['sha']==file_sha256(f/'eval.parquet')
  g=pd.read_parquet(f/'eval.parquet')
  assert set(g.idx)==set(i) and np.array_equal(g.y,c.labels[g.idx])
  frames.append(g.assign(site=site,seed=seed))
  roles.append(dict(site=site,seed=seed,**{k:len(v) for k,v in s.items()}))
  if seed!=17:continue
  e=Replay.__new__(Replay);e.c=c;e.seed=seed;e.kind='R1';e.cache={};e.groups=np.full(935,0);e.models=[joblib.load(d/'R1_1.joblib')];e.fixed=np.array(json.load(open(d/'fit.json'))['order'])
  t=build5(e,None,i,4,2,'fixed')
  for j in range(len(i)):
   patterns.append(dict(site=site,first=c.slots[t.prefix[j,0]],second=c.slots[t.prefix[j,1]],oct=(t.prefix[j]>=8).any(),colpo=((t.prefix[j]>=2)&(t.prefix[j]<5)).any(),hpv=0 in t.prefix[j],tct=1 in t.prefix[j]))
  for k in range(4):
   for j in range(20):menus.append(dict(site=site,plan=k,service=c.slots[j],n=(t.plans[:,k,2:]==j).sum()))
 pd.DataFrame(patterns).groupby(list(patterns[0])).size().reset_index(name='n').to_csv(R/'prefix_distribution.csv',index=False)
 pd.DataFrame(menus).to_csv(R/'menu_coverage.csv',index=False)
 pd.DataFrame(roles).to_csv(R/'splits.csv',index=False)
 df=pd.concat(frames);m=df.groupby(['method','site']).utility.mean().groupby('method').mean()
 ref=pd.read_csv(root/'macro.csv').query("kind=='fixed' and B==4 and d==2").set_index('method')
 assert (m-ref.utility).abs().max()<1e-10
 m.to_csv(R/'v5.csv')
 z=df.pivot(index=['site','seed','idx'],columns='method',values='utility')
 delta=z.joint-z.hidden
 print(m,df.query("method=='joint'").groupby('site').change.mean().mean(),delta.clip(lower=0).groupby(level=0).mean().mean(),delta.clip(upper=0).groupby(level=0).mean().mean())
 x=scan();assert x.shape==(935,12,10,65) and np.isfinite(x).all()
 v=x[:,:,4,:32];v=v/np.linalg.norm(v,axis=2,keepdims=True)
 assert np.max(abs(c.evidence[:,8:]-v))<2e-5
 outside=load_cohort(ext,config)
 a=[]
 for h in [c,outside]:
  for site in np.unique(h.centers):
   m=h.centers==site
   a.append(dict(site=site,n=m.sum(),pos=h.labels[m].sum(),**dict(zip(h.slots,h.available[m].sum(0)))))
 pd.DataFrame(a).to_csv(R/'service_availability.csv',index=False)
 def keys(h):
  return [hashlib.sha256(x.tobytes()).hexdigest() for x in h.evidence[:,8:]]
 ks=keys(outside);counts=Counter(ks)
 existing=set(keys(c));known=set(c.ids)
 ok=np.array([k not in existing and counts[k]==1 and i not in known for k,i in zip(ks,outside.ids)])
 ok &= outside.available[:,8:].all(1)
 np.save(P/'outside_ok.npy',ok)
 print('outside',len(ks),len(set(ks)),len(set(ks)&set(keys(c))),len(set(c.ids)&set(outside.ids)),ok.sum(),outside.available[:,2:8].sum())
if __name__=='__main__':run()
