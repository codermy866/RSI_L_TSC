from .bank import *
def audit():
 tasks=pd.read_csv(v6/'tasks.csv')
 assert len(tasks)==105 and tasks.actions.sum()==5323344
 v=[]
 for site,seed in itertools.product(sites,spec['seeds']):
  c,s,d=load(site,seed)
  p=v6/'private'/f'{site}_{seed}'/'A1'
  assert file_sha256(p/'eval.parquet')==json.loads((p/'DONE').read_text())['sha']
  g=pd.read_parquet(p/'eval.parquet')
  x=g.groupby(['idx','method']).utility.mean().unstack()
  assert set(x.index)==set(s['test'])
  v.append((x.M6-x.M1).mean())
 assert abs(np.mean(v)+.014118)<1e-6
 root=Path(os.environ['R5'])
 ds=[]
 for site,seed in itertools.product(sites,spec['seeds']):
  x=pd.read_parquet(root/'private'/f'{site}_{seed}_fixed_4_2/eval.parquet')
  u=x.pivot(index='idx',columns='method',values='utility')
  ds.append([x[x.method=='joint'].change.mean(),(u.joint-u.hidden).mean()])
 assert np.allclose(np.mean(ds,0),[.52929859,.000088046],atol=1e-7)
 print(np.mean(ds,0),np.mean(v),flush=True)
if __name__=='__main__':audit()
