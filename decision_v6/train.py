from .model import *
def solve(site,seed,smoke):
 dest=P/'smoke' if smoke else folder(site,seed)
 c,s,d=load(site,seed)
 for name in protocol['conditions']:
  done=dest/(name+'.lock')
  if done.exists():continue
  start=time.time();t=prepare(dest/(name+'.npz'))
  train=subset(t,np.isin(t.i,s['train']));dev=subset(t,np.isin(t.i,s['discover' if smoke else 'verify']))
  assert not set(train.i)&set(dev.i)
  pack=restore(learn(train,seed),train)
  v=predict6(pack,given(dev))
  assert np.array_equal(v['M1'],v['Masked'])
  vals={k:values(dev,z) for k,z in v.items()}
  vals['M0']=dev.u[np.arange(len(dev.i)),dev.default]
  score={k:avg(dev,a) for k,a in vals.items()}
  best=max(protocol['baseline_pool'],key=score.get)
  dlt=pd.Series(vals['M6']-vals['M1']).groupby(dev.i).mean()
  meta=dict(score=score,best=best,n_train=len(set(train.i)),n_verify=len(dlt),seconds=time.time()-start,
   mde=float(2.8*dlt.std()/np.sqrt(len(dlt))),peak=torch.cuda.max_memory_allocated(),gpu=os.getenv('CUDA_VISIBLE_DEVICES'))
  torch.save(pack,dest/(name+'.pt'))
  done.write_text(json.dumps(meta))
  print(site,seed,name,meta['n_train'],meta['seconds'],flush=True)
if __name__=='__main__':
 if sys.argv[1]=='smoke':solve('enshi',17,True)
 else:
  for j,(s,k) in enumerate(itertools.product(sites,spec['seeds'])):
   if j%2==int(sys.argv[1]):solve(s,k,False)
