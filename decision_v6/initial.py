"""Exploratory paired diagnostic of first vs subsequent OCT acquisition."""
from .statistics import *

def run():
 rows=[];risk=[]
 for site,seed in itertools.product(sites,spec['seeds']):
  e,y=reader(site,seed)
  ids=e.s['test']
  t=subset((a:=prepare(folder(site,seed)/'A1.npz')),np.isin(a.i,ids))
  before=e.predict(t.i,empty(t.i))
  first=probability_loss(t.y,before,2)-probability_loss(t.y,t.p,2)
  for label in [0,1]:
   g=t.y==label
   risk.append(dict(site=site,seed=seed,label=label,before=before[g].mean(),after=t.p[g].mean(),gain=first[g].mean()))
  for k in range(12):
   r=t.k==8+k
   rows.append(dict(site=site,seed=seed,point=k+1,first=first[r].mean(),next_oct=np.nanmean(t.u[r,5:]),next_colpo=t.u[r,2:5].mean(),next_clinical=np.nanmean(t.u[r,:2],1).mean()))
 save(pd.DataFrame(rows),'initial')
 save(pd.DataFrame(risk),'risk_shift')
if __name__=='__main__':run()
