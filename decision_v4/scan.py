import os,json,sys,hmac,csv,re,time,torch,numpy as np
from pathlib import Path
from PIL import Image
from torchvision.models import convnext_tiny
from torch.utils.data import DataLoader
root=Path('../RSI_L_TSC/research/data/real')
D=Path('results/v4/private')
class Frames:
 def __init__(self,paths):self.paths=paths
 def __len__(self):return len(self.paths)
 def __getitem__(self,i):
  with Image.open(self.paths[i]) as im:
   return torch.from_numpy(np.array(im.convert('RGB').resize((160,160),Image.Resampling.BILINEAR))).permute(2,0,1)
@torch.inference_mode()
def main(g):
 tick=time.time()
 key=(root/'patient_id.key').read_bytes()
 data=Path('/data2/5Center_datas/5centers_multi')
 lookup={hmac.new(key,r['ID'].encode(),'sha256').hexdigest():data/s/'oct'/r['OCT'] for s in ['train','test'] for r in csv.DictReader(open(data/(s+'_labels.csv'),encoding='utf-8-sig'))}
 rows=[json.loads(l) for l in open(os.environ['DATA'])]
 net=convnext_tiny();net.load_state_dict(torch.load(root/'convnext_tiny-983f1562.pth',weights_only=True,map_location='cpu'));net.eval().cuda()
 proj=torch.tensor(np.random.default_rng(731).normal(0,1/np.sqrt(32),(768,64)),device='cuda',dtype=torch.float32)
 proj[:,:32]=torch.tensor(np.random.default_rng(731).normal(0,1/np.sqrt(32),(768,32)),device='cuda',dtype=torch.float32)
 mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None];sd=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
 for k in range(g*40,len(rows),80):
  f=D/f'scan{k}.npy'
  if f.exists():continue
  paths=[]
  for row in rows[k:k+40]:
   mp={}
   for p in lookup[row['patient_id']].iterdir():
    m=re.search(r'_C(\d+)_.*?(\d+)$',p.stem,re.I)
    if m:mp[int(m[1]),int(m[2])]=p
   assert len(mp)==120
   paths.extend(mp[j] for j in sorted(mp))
  res=[];gpu=0
  for x in DataLoader(Frames(paths),batch_size=96,num_workers=4):
   t=time.perf_counter();z=x.cuda()/255
   h=net.classifier[0](net.avgpool(net.features((z-mean)/sd))).flatten(1)@proj
   res.append(torch.cat([h,z.std((1,2,3))[:,None]],1).cpu().numpy());gpu+=time.perf_counter()-t
  np.save(f.with_suffix('.tmp.npy'),np.concatenate(res).reshape(-1,12,10,65));f.with_suffix('.tmp.npy').replace(f)
  print(k,len(paths),gpu,time.time()-tick,torch.cuda.max_memory_allocated(),flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
