from pathlib import Path
import sys,subprocess,json,os,time,fcntl,csv,hashlib
D=Path('results/v4');p=json.load(open('configs/v4/plan.json'))
jobs=[(s,str(k),str(b),m) for m in ['main','vision'] for b in (p['budgets'] if m=='main' else [4]) for s in p['sites'] for k in p['seeds']]
def worker(g):
 os.environ['CUDA_VISIBLE_DEVICES']=g
 guard=open(D/'private'/('worker'+g),'w');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for args in jobs:
  s,k,b,m=args;tag=f'{m}_{s}_{k}_{b}';f=D/'private'/tag
  if m=='vision' and len(list((D/'private').glob('scan[0-9]*.npy')))!=24:continue
  f.mkdir(exist_ok=True)
  with open(f/'guard','w') as lock:
   try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:continue
   if (f/'DONE').exists():continue
   for retry in range(2):
    with open(D/'logs'/tag,'a') as log:
     print(time.ctime(),g,tag,flush=True)
     (f/'device').write_text(g)
     if subprocess.call([sys.executable,'-m','decision_v4.job',*args],stdout=log,stderr=log)==0:break
     print('retry',tag,flush=True)
def main():
 assert (D/'private/smoke_enshi_17_4/DONE').exists()
 with open(D/'plan.csv','w') as f:
  w=csv.writer(f);w.writerow(['site','seed','budget','mode']);w.writerows(jobs)
 procs=[subprocess.Popen([sys.executable,'-m','decision_v4.queue',g]) for g in '01']
 while any(a.poll() is None for a in procs):
  with open(D/'logs/resources','a') as f:
   print(time.ctime(),len(list((D/'private').glob('*/DONE'))),subprocess.getoutput('nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader; free -m|head -2; df -h .|tail -1'),file=f)
  time.sleep(15)
 assert all(a.wait()==0 for a in procs)
if __name__=='__main__':
 if len(sys.argv)>1:worker(sys.argv[1])
 else:main()
