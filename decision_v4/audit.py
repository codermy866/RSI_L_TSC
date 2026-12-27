from decision_v3.data import *
D=Path('results/v4')
rows=[];match=[]
for x in pd.read_csv(out/'TASK_STATUS.csv').query("reader=='R1' and budget==4").itertuples():
 f=priv/x.task
 c,s,d=load(x.site,x.seed)
 assert file_sha256(f/'evaluation.csv.gz')==(f/'DONE').read_text()
 df=pd.read_csv(f/'evaluation.csv.gz')
 assert set(df.idx)==set(s['test']) and np.array_equal(df.y,c.labels[df.idx])
 df['u']=-probability_loss(df.y.to_numpy(),df.p.to_numpy(),2)-.025*df.calls
 # stochastic trajectories average losses rather than probabilities
 assert np.allclose(df.u[df.start=='A'],df.utility[df.start=='A'])
 assert np.allclose(df.utility,-df.loss-.025*df.calls)
 for mode in ['stop','strict']:
  a,b=[np.load(f/f'M6_{k}_{mode}_0_A_deployed.npz') for k in ['pair','fixed']]
  assert np.array_equal(a['i'],b['i'])
  match.append(dict(center=x.site,seed=x.seed,mode=mode,mismatch=(a['actions'][:,0]!=b['actions'][:,0]).mean(),calls=(a['calls']-b['calls']).mean()))
 df=df.query("start=='A' or (protocol=='sample' and (method=='Frozen' or (status=='final' and method in ['Full','LongKL'])))")
 rows.append(df.groupby(['start','protocol','method']).utility.mean().reset_index().assign(center=x.site,seed=x.seed))
r=pd.concat(rows);r.to_csv('results/v3_reproduction.csv',index=False)
v=r.groupby(['start','protocol','method']).utility.mean()
for name in ['solver','rsi_rounds']:
 t=pd.read_csv(out/(name+'.csv')).query("reader=='R1' and aggregation=='macro' and (start=='A' or status=='final' or method=='Frozen')").set_index(['start','protocol','method'])
 assert (v-t.utility).abs().max()<1e-9
m=pd.DataFrame(match);m.to_csv(D/'first.csv',index=False)
print(m.groupby('mode')[['mismatch','calls']].mean(),v.loc['A','stop'].filter(like='M6'))
