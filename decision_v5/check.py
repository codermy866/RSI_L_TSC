from .study import *
from itertools import product
if __name__=='__main__':
 plan=[]
 for site,k in product(spec['centers'],spec['seeds']):
  for kind,B,d in spec['settings']:plan.append(dict(site=site,seed=k,kind=kind,B=B,d=d))
 pd.DataFrame(plan).to_csv(root/'plan.csv',index=False)
 e,w,y=setup('enshi',17,4)
 for kind,B,d in spec['settings']:
  t=build5(e,w,e.s['discover'],B,d,kind)
  assert np.array_equal(t.plans[:,:,:d],np.repeat(t.prefix[:,None,:],4,axis=1))
  assert (t.x[:,:22]==np.c_[e.c.initial[t.i],e.c.available[t.i]]).all()
  p,ok=permute(t,17)
  assert (p[:,ok]!=np.arange(len(t.i))[ok]).all()
  for a in p:
   assert (t.prefix==t.prefix[a]).all() and (e.c.available[t.i]==e.c.available[t.i[a]]).all()
 print('9 settings checked')
