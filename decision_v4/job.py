from .evolve import *
import sys
def job(site,seed,B,folder,mode='main'):
 torch.set_num_threads(1);torch.manual_seed(seed);np.random.seed(seed)
 folder.mkdir(exist_ok=True,parents=True);start=time.time()
 e,w,y=setup(site,seed,B);scan=None
 if mode=='vision':
  scan=np.concatenate([np.load(D/'private'/f'scan{k}.npy') for k in range(0,935,40)])
  assert scan.shape==(935,12,10,65)
  f=scan[:,:,4,:32];f=f/np.linalg.norm(f,axis=2,keepdims=True)
  print('representative agreement',np.mean(np.sum(e.c.evidence[:,8:]*f,2)),flush=True)
 fan=3 if B==4 else 2
 def prepare(role,condition='clean'):
  ids=e.s[role]
  return build(e,w,ids,B,scan,condition,fan)
 rows=[];events=[];modelstats=[];rounds={};accept=[];dev=[]
 if B>1:
  tr=score(prepare('train'),y);ve=score(prepare('verify'),y);ca=score(prepare('cal'),y)
  print('tree',time.time()-start,flush=True)
  packs=fit(tr,seed,e.c.centers,B==4)
  rad=calibrate(estimates4(packs,ca),ca)
  def scores4(t):return methods(estimates4(packs,t),rad)
  vs=scores4(ve)
  for k,a in vs.items():
   if k!='sd':dev.append(dict(method=k,verify=weighted_centers(e,ve.ids,run(ve,a,True)[0].utility.values).mean()))
  keys=['pair','abs','rank','focus','deep','boot','robust']
  chosen=max((r for r in dev if r['method'] in keys),key=lambda x:x['verify'])['method']
  if B==4 and mode!='vision':
   co=score(prepare('confirm'),y)
   bases=[scores4(t)['A2'] for t in [tr,ve,co]]
   for arm in ['trigger','execution','A4','world','alternate','A5']:
    hist,final,info=evolve(e,tr,ve,co,bases,arm)
    rounds[arm]=(hist,final);accept.extend(info)
   pd.DataFrame(accept).to_csv(folder/'gates.csv',index=False)
  pd.DataFrame(dev).to_csv(folder/'dev.csv',index=False)
  torch.save((packs,rad,rounds,chosen),folder/'frozen.pt')
 else:chosen='P0';rad=0
 (folder/'lock.json').write_text(json.dumps(dict(chosen=chosen,rad=float(rad),seed=seed,B=B,fan=fan)))
 assert np.all(e.c.labels==-1)
 conditions=['clean']
 if B==4 and mode=='main':conditions+=['zero','constant','shuffle','noise0.5','noise1.5','error0.05','error0.2','missing','hetero','static','bundle']
 for cond in conditions:
  t=prepare('discover' if mode=='smoke' else 'test',cond)
  if B>1:
   a=scores4(t);a['Selected']=a[chosen]
   for arm,(hist,final) in rounds.items():
    if cond=='clean':
     for j,(candidate,kept) in enumerate(hist,1):
      a[arm+'_'+str(j)]=steps(kept,t,a['A2'])
      a[arm+'cand_'+str(j)]=steps(candidate,t,a['A2'])
    a[arm]=steps(final,t,a['A2'])
  else:a={k:None for k in ['P0','P1','P2','P3','P4','P5','P6','A1','A2','A3']}
  score(t,y)
  if B>1:
   target=diff(targets(t))[:,1];sd=a['sd'][:,1]
   for k,v in a.items():
    if k in ["sd"] or 'cand' in k or k.endswith(tuple('_'+str(j) for j in range(1,7))):continue
    pred=v[:,1];non=abs(target)>1e-9
    modelstats.append(dict(condition=cond,method=k,mae=abs(pred-target).mean(),direction=((pred[non]>0)==(target[non]>0)).mean(),coverage=(target>=pred-rad).mean(),simultaneous=np.mean([np.all((pred-target)[np.concatenate([h.i for h in t.levels])==i]<=rad) for i in t.ids]) if k=='pair' else np.nan,uncert_good=sd[target>1e-9].mean() if (target>1e-9).any() else np.nan,uncert_bad=sd[target< -1e-9].mean() if (target< -1e-9).any() else np.nan))
   a.pop('sd')
  for strict in [True,False]:
   if B>1:a['P7']=oracle(t,strict)
   else:a['P7']=None
   def emit(k,v,schedule=None,price=0):
    save=cond=='clean' and B>1 and mode!='vision' and k in ['P0','P1','P2','P3','P4','P5','P6','A1','A2','A3','A4','A5','Matched','Shuffled','P7']
    tm=time.perf_counter()
    df,log,sc=run(t,v,strict,price,save,schedule)
    df['batch_ms']=1000*(time.perf_counter()-tm)
    rows.append(df.assign(method=k,condition=cond,strict=strict,price=price))
    if log:events.extend([l.assign(method=k,strict=strict) for l in log])
    return sc
   for k,v in a.items():
    if cond!='clean' and k not in ['P0','P1','P6','A1','A2','A3','A5','P7']:continue
    emit(k,v)
   if B>1 and cond=='clean':
    # Exact timing controls for strict binary trigger: permute whole schedules or all slots.
    if strict:
     sc=run(t,a['A2'],True)[2];rng=np.random.default_rng(seed)
     emit('Matched',a['A2'],rng.permutation(sc.ravel()).reshape(sc.shape))
     emit('Shuffled',a['A2'],rng.permutation(sc))
    if B==4 and mode!='vision':
     for price in [.005,.01,.015,.02,.025,.05,.1]:
      for k in ['P0','P1','A2','A3','A5']:emit(k,a[k],price=price)
 df=pd.concat(rows)
 assert not df.duplicated(['condition','idx','method','strict','price']).any()
 if B==1:assert df.groupby('idx').utility.std().max()<1e-10
 df.to_parquet(folder/'eval.parquet',index=False)
 if events:pd.concat(events).to_parquet(folder/'events.parquet',index=False)
 if modelstats:pd.DataFrame(modelstats).to_csv(folder/'model.csv',index=False)
 (folder/'DONE').write_text(json.dumps(dict(seconds=time.time()-start,peak=torch.cuda.max_memory_allocated(),rows=len(df),hash=file_sha256(folder/'eval.parquet'))))
 print('done',time.time()-start,len(df),flush=True)
if __name__=='__main__':
 _,site,seed,b,mode=sys.argv
 job(site,int(seed),int(b),D/'private'/f'{mode}_{site}_{seed}_{b}',mode)
