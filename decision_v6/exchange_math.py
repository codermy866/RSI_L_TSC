import numpy as np
def center(y,m):
 return np.where(m,y-(np.where(m,y,0).sum(1)/m.sum(1))[:,None],0)
def double(y):
 return y-y.mean(1,keepdims=True)-y.mean(0,keepdims=True)+y.mean()
def exchange(y,i,j,a,b):return y[i,a]+y[j,b]-y[i,b]-y[j,a]
def strata(t,fine=False):
 groups={}
 for j in range(len(t.i)):
  key=(t.m[j].tobytes(),t.L[j].tobytes())
  if fine:key+=(int(t.x[j,1]),int(np.floor(t.x[j,0]*2)))
  groups.setdefault(key,[]).append(j)
 return [np.array(g) for g in groups.values()]
def partners(groups,n,seed):
 rng=np.random.default_rng(seed);idx=np.arange(n)
 for g in groups:
  if len(g)>1:
   a=rng.permutation(g);idx[a]=np.roll(a,1)
 return idx
def samples(t,seed,epochs):
 # one distinct partner per supported state, balanced action draws on common support
 rng=np.random.default_rng(seed);g=strata(t)
 js=np.stack([partners(g,len(t.i),seed+17*j) for j in range(epochs)])
 r=np.arange(len(t.i))
 assert np.all((t.i[js]!=t.i)|(js==r))
 assert (t.L[js[0]]==t.L).all()
 order=np.argsort(~t.L,axis=1);n=t.L.sum(1)
 a=rng.integers(n,size=js.shape);b=(a+1+rng.integers(n-1,size=js.shape))%n
 return js,order[r,a],order[r,b]
