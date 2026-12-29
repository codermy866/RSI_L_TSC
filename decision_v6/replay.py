from .audit import *
import time
protocol=json.load(open('configs/v6/protocol.json'))
slots=np.array([0,1,2,3,4,*range(8,20)])
pairs=np.array(list(itertools.combinations(slots,2)))
def reader(site,seed,external=False):
 c,s,d=load(site,seed)
 f=next(priv.glob(f'{site}_{seed}_R1_B4_*'))
 e=Replay.__new__(Replay);e.s=s;e.kind='R1';e.seed=seed;e.cache={}
 e.fixed=np.array(json.load(open(d/'fit.json'))['order'])
 e.groups,models=joblib.load(f/'oof.joblib')
 e.models=models+[joblib.load(d/'R1_1.joblib')]
 assert set(np.where(e.groups<3)[0])==set(s['train'])
 if external:
  c=load_cohort(ext,config);e.groups=np.full(len(c.ids),3)
  e.s={'test':np.where(np.load(P/'outside_ok.npy'))[0]}
 e.c=c;y=c.labels.copy();e.c.labels=np.full(len(y),-1)
 return e,y
def states(e,ids,name,v=None):
 c=e.c;cond=name[0];multi=name[1]!='1'
 if cond=='B':ids=ids[c.available[ids,0]]
 if cond=='D':
  init,prefix,plans=menu(e,None,ids,4,2,'fixed')
  i=ids;k=np.full(len(i),-1);base=empty(i);seen=mask(prefix)
 else:
  i=np.repeat(ids,12);k=np.tile(np.arange(8,20),len(ids))
  base=empty(i)
  if cond in 'BC':base[:,0 if cond=='B' else 2]=True
  seen=base.copy();seen[np.arange(len(i)),k]=1
 legal=c.available[i]&~seen
 assert (seen<=c.available[i]).all()
 if name=='E1':legal[:,:8]=False
 actions=pairs if multi else slots[:,None]
 available=legal[:,actions].all(2)
 if name[1]=='4':
  if cond=='D':a=plans[:,:,2:]
  else:
   orders=[e.fixed,np.r_[8:20,0:8],np.r_[14:20,8:14,0:8],np.r_[0:2,19:7:-1,2:8]]
   a=np.stack([top(-np.argsort(np.tile(o,(len(i),1))).astype(float),legal,2) for o in orders],1)
   ranked=top(-np.argsort(np.tile(e.fixed,(len(i),1))).astype(float),legal,14)
   for j in range(1,4):
    for shift in range(14):
     code=bits[a].sum(2);dup=(code[:,:j]==code[:,j,None]).any(1)
     if not dup.any():break
     a[dup,j]=np.roll(ranked[dup],-shift-1,axis=1)[:,:2]
  keep=bits[a[:,0]].sum(1)
  available &= (bits[actions].sum(1)[None,:,None]==bits[a].sum(2)[:,None,:]).any(2)
  assert (available.sum(1)==4).all()
  default=(bits[actions].sum(1)[None,:]==keep[:,None]).argmax(1)
 else:
  n=legal.sum(1);assert (available.sum(1)==(n*(n-1)//2 if multi else n)).all()
  default=available.argmax(1)
 before=e.predict(i,seen);p0=e.predict(i,base)
 ctx=np.where(base[:,:,None],c.evidence[i],0).sum(1)
 x=np.c_[c.initial[i],c.available[i],seen,logit(p0),ctx]
 if cond=='D':feedback=c.evidence[i[:,None],prefix].reshape(len(i),-1)
 else:
  feedback=c.evidence[i,k]
  if v is not None:
   z=v[i,k-8,:,:32];z=z/np.linalg.norm(z,axis=2,keepdims=True).clip(1e-6)
   feedback=np.c_[feedback,z.mean(1),z.std(1)]
 f=np.c_[logit(before)-logit(p0),feedback]
 return NS(i=i,k=k,x=x,f=f,m=seen,L=available,default=default,p=before,a=actions)
def replay(e,t):
 # All outcomes isolated in the scoring bank. NaN denotes illegal support.
 val=np.full(t.L.shape,np.nan)
 r,j=np.nonzero(t.L)
 for ix in range(0,len(r),16384):
  h=r[ix:ix+16384];q=j[ix:ix+16384]
  val[h,q]=e.predict(t.i[h],t.m[h]|mask(t.a[q]))
 assert np.array_equal(np.isfinite(val),t.L)
 return val
def bank(e,y,ids,name,v,path):
 t=states(e,ids,name,v)
 val=replay(e,t)
 np.savez_compressed(path,i=t.i,k=t.k,x=t.x,f=t.f,m=t.m,L=t.L,default=t.default,p=t.p,a=t.a,after=val,y=y[t.i],site=e.c.centers[t.i])
def folder(site,seed):return P/f'{site}_{seed}'
def process(site,seed,smoke=False):
 t0=time.time();e,y=reader(site,seed)
 dest=P/'smoke' if smoke else folder(site,seed);dest.mkdir(exist_ok=True)
 ids=np.r_[e.s['train'][:80],e.s['discover'][:16]] if smoke else np.concatenate([e.s[r] for r in ['train','verify','test']])
 for name in protocol['conditions']:
  path=dest/(name+'.npz')
  if path.exists():continue
  tmp=dest/'replay.tmp.npz';bank(e,y,ids,name,scan_cache,tmp);tmp.replace(path)
  print(site,seed,name,len(e.cache),time.time()-t0,flush=True)
 (dest/'REPLAY').touch()
if __name__=='__main__':
 scan_cache=scan()
 if sys.argv[1]=='smoke':process('enshi',17,True)
 else:
  for j,(site,seed) in enumerate(itertools.product(sites,spec['seeds'])):
   if j%2==int(sys.argv[1]):process(site,seed)
