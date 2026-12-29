from .model import *
from decision_v4.scan import Frames,root as archive
import csv,re,hmac
from torchvision.models import convnext_tiny
@torch.inference_mode()
def run():
 e,y=reader('enshi',17)
 src=Path('/data2/5Center_datas/5centers_multi');key=(archive/'patient_id.key').read_bytes()
 known=set(e.c.ids)
 row=next(r for r in csv.DictReader(open(src/'train_labels.csv',encoding='utf-8-sig')) if hmac.new(key,r['ID'].encode(),'sha256').hexdigest() in known)
 octs=sorted(p for p in (src/'train/oct'/row['OCT']).iterdir() if re.search('_C0*1_',p.name,re.I))
 assert len(octs)==10
 col=sorted(p for p in (src/'train/col'/row['ID']).iterdir() if p.is_file())
 net=convnext_tiny();net.load_state_dict(torch.load(archive/'convnext_tiny-983f1562.pth',map_location='cpu',weights_only=True));net.eval().cuda()
 proj=tensor(np.random.default_rng(731).normal(0,1/np.sqrt(32),(768,32)))
 log=[]
 def bench(name,fn,n=50):
  for j in range(5):fn()
  data=[]
  for j in range(n):
   torch.cuda.synchronize();tic=time.perf_counter();fn();torch.cuda.synchronize()
   data.append(1e3*(time.perf_counter()-tic))
  log.append(dict(name=name,mean=np.mean(data),median=np.median(data),p95=np.percentile(data,95),n=n))
 for name,paths in [('oct_one',octs[4:5]),('oct_ten',octs),('colpo_one',col[:1])]:
  x=torch.stack(list(Frames(paths)))
  def encode():
   z=(x.cuda()/255-tensor([.485,.456,.406])[None,:,None,None])/tensor([.229,.224,.225])[None,:,None,None]
   return F.normalize(net.classifier[0](net.avgpool(net.features(z))).flatten(1)@proj).cpu()
  bench(name,encode)
 f=folder('enshi',17)
 t=prepare(f/'A1.npz');z=subset(t,np.array([0]))
 pack=torch.load(f/'A1.pt',weights_only=False)
 def policy():
  x=scaled(z.x,pack['st']);u=scaled(z.f,pack['sf']);blank=np.c_[x,u*0]
  q=forward(pack['M1'],blank)+forward(pack['M6'],np.c_[x,u-pack['mu'].predict(x)])-forward(pack['M6'],blank)
  return choose(z,q)
 def cold():e.cache={};return replay(e,z)
 bench('network',policy);bench('evaluate_all_legal',cold);bench('cached_all',lambda:replay(e,z))
 def service():
  a=policy();e.cache={}
  e.predict(z.i,z.m|mask(z.a[a]))
 bench('policy_and_one_reader',service)
 pd.DataFrame(log).to_csv(R/'latency.csv',index=False)
if __name__=='__main__':run()
