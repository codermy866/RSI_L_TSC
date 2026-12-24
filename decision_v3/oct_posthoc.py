from .data import *
from sklearn.metrics import roc_auc_score
dst=out/'oct_posthoc'
dst.mkdir(exist_ok=True)
rows=[];oof=[]
for r in pd.read_csv(out/'TASK_STATUS.csv').query("reader=='R1' and budget==4").itertuples():
 c,s,d=load(r.site,r.seed);ids=s['test'];y=c.labels[ids];model=joblib.load(d/'R1_1.joblib')
 with np.load(priv/r.task/'states.npz') as z:
  m=z['m'];leg=z['legal'][:,8:];v=z['G'][:,8:];w=z['w']/z['legal'].sum(1)
  for k in range(4):
   sel=leg & (m[:,8:].sum(1)==k)[:,None]
   oof.append([r.site,r.seed,k,np.average(v[sel],weights=np.broadcast_to(w[:,None],v.shape)[sel])])
 for base in ['initial','clinical','non_oct']:
  a=empty(ids);n=dict(initial=0,clinical=2,non_oct=8)[base];a[:,:n]=c.available[ids,:n]
  for k in [0,1,4,12]:
   ps=[]
   for j in range(12 if k in [1,4] else 1):
    mask=a.copy();mask[:,8+(j+np.arange(k))%12]=True
    ps.append(model.predict_proba(design(c,ids,mask,True))[:,1])
   p=np.array(ps);loss=probability_loss(y,p,2)
   if not k:ref=loss;before=p
   rows.append([r.site,r.seed,base,k,np.mean([roc_auc_score(y,q) for q in p]),(ref-loss).mean(),(ref-loss).mean()-.025*k,(ref-loss)[:,y==1].mean(),(ref-loss)[:,y==0].mean(),probability_loss(y,p,1).mean(),p.mean(),(p-before).mean(),(p-before)[:,y==1].mean(),(p-before)[:,y==0].mean()])
g=pd.DataFrame(rows,columns='center seed base k auc gross net pos neg ordinary meanp shift shift_pos shift_neg'.split())
g.to_csv(dst/'replay.csv',index=False)
h=pd.DataFrame(oof,columns='held seed prior_oct net'.split());h.to_csv(dst/'oof.csv',index=False)
print(h.groupby('prior_oct').net.mean())
print(g.groupby(['base','k']).mean(numeric_only=True).round(4))
print(g.query("base=='initial' and k==1").groupby('center').mean(numeric_only=True).round(4))
