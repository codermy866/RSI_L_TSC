"""Known conditional optima, independent of medical outcomes."""
from .statistics import *

def run():
 rows=[]
 for j,amp in [(1,0),(2,0),(3,1),(4,1),(5,0),(6,1),(6,.25),(6,.5),(6,0)]:
  def design(n):
   f,z=np.tile([[-1,-1],[-1,1],[1,-1],[1,1]],(n//4,1)).T
   a=np.array([-1.,1.])
   b=np.tile(a*(0 if j in (1,3,4) else .15),(n,1))
   shift=(f if j in (1,5) else 0*f)[:,None]
   u=b+shift+amp*np.outer(z if j==4 else f,a)
   return f[:,None].astype('f'),u,b,b if j==4 else u
  x,u,b,_=design(256)
  t=NS(i=np.arange(len(x)),m=np.zeros_like(x,bool),L=np.ones_like(u,bool))
  draw=[torch.as_tensor(p,device='cuda') for p in samples(t,17,protocol['epochs'])]
  assert torch.all(draw[0]!=torch.arange(len(x),device="cuda"))
  net=trainnet(x,center(u-b,t.L),t,17,'exchange',draw)
  x,_,b,v=design(128)
  h=forward(net,x)-forward(net,0*x)
  r=np.arange(len(x));act=(b+h).argmax(1)
  gap=v.max(1)-v[r,act]
  rows.append(dict(environment=j,amplitude=amp,regret=gap.mean(),switch=(act!=b.argmax(1)).mean(),gain=(v[r,act]-v[r,b.argmax(1)]).mean(),max_contrast=np.abs(np.diff(h)).max()))
 save(pd.DataFrame(rows),'controls')
if __name__=='__main__':run()
