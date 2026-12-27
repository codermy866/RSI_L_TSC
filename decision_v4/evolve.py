from .learn import *
def long_returns(t,sc):
 best=None;out=[]
 for h,a in reversed(list(zip(t.levels,pieces(t,sc)))):
  u=h.U.copy()
  if best is not None:u[:,:-1]=best.reshape(-1,t.fan)
  best=u[np.arange(len(a)),a.argmax(1)]
  out.append(u)
 return np.vstack(out[::-1])
def steps(pack,t,base):
 s=base.copy()
 for branch,model,eta in pack:
  a=apply(model,t)
  if branch=='world':s=a
  elif branch=='trigger':
   s[:,1:-1]+=eta*a[:,1:-1].max(1,keepdims=True);s[:,-1]+=eta*a[:,-1]
  elif branch=='execution':
   v=s[:,1:-1];s[:,1:-1]=v+eta*a[:,1:-1];s[:,1:-1]+=v.copy().max(1,keepdims=True)-s[:,1:-1].max(1,keepdims=True)
  else:s+=eta*a
 return s
def evolve(e,tr,ve,co,bases,arm):
 def utility4(t,s):return run(t,s,False)[0].utility.values
 current=[];hist=[];best=[];top=0;info=[]
 init=utility4(ve,bases[1])
 for j in range(1,7):
  branch=('world' if j%2 else 'trigger') if arm=='alternate' else arm
  a=steps(current,tr,bases[0]);u=long_returns(tr,a)
  if branch=='world':u=targets(tr)
  model=learn(tr,e.seed+j,loss='pair' if branch=='world' else 'focus',labels=u)
  eta=1.;kl=0
  while True:
   candidate=current+[(branch,model,eta)]
   new=steps(candidate,tr,bases[0])
   oldp=softmax(a/.1,axis=1);newp=softmax(new/.1,axis=1)
   kl=(newp*np.log((newp+1e-15)/(oldp+1e-15))).sum(1).mean()
   if kl<=.08 or branch=='world' or eta<1e-5:break
   eta/=2
  v=utility4(ve,steps(candidate,ve,bases[1]));prev=utility4(ve,steps(current,ve,bases[1]))
  delta=weighted_centers(e,ve.ids,v-prev)
  keep=(delta.mean()>0 and delta.min()>=-.02) or arm=='A4'
  if keep:
   current=candidate
   gain=weighted_centers(e,ve.ids,v-init).mean()
   if gain>top:best=current;top=gain
  hist.append((candidate,current))
  info.append(dict(arm=arm,round=j,kl=kl,accepted=keep,verify=delta.mean(),worst=delta.min(),step=eta))
 final=[];lo=np.nan
 if arm=='A4':final=current
 elif best:
  d=utility4(co,steps(best,co,bases[2]))-utility4(co,bases[2])
  lo=confirm(e,co.ids,d)
  if lo>0:final=best
 for r in info:r.update(selected=len(best),retained=len(final),lower=lo)
 return hist,final,info
