import os,sys,time,subprocess,traceback,fcntl,json,hashlib,platform,resource
from pathlib import Path
from .data import *
from contextlib import contextmanager
@contextmanager
def locked():
    with open(priv/'lock','a') as f:
        fcntl.flock(f,fcntl.LOCK_EX);yield
def hashcode():
    return {str(p):file_sha256(p) for pattern in ['decision_v3/*.py','decision_v3/config.json','decision_v2/*.py','rsi_tsc/*.py','TSC_V3/*','v3.env','configs/agent6.json'] for p in Path('.').glob(pattern) if p.is_file()}
def plan_jobs():
    files=hashcode()
    info=dict(code=files,version=subprocess.getoutput('git rev-parse HEAD'),branch=subprocess.getoutput('git branch --show-current'),hardware=subprocess.getoutput('nvidia-smi; free -h; df -h .; lscpu'),config=cfg,dataset=file_sha256(os.environ['DATA']),python=platform.python_version(),cuda=torch.version.cuda,torch=torch.__version__,command='source v3.env && python -m decision_v3.cli run')
    import importlib.metadata as md
    info['versions']={x.name:x.version for x in md.distributions()}
    info['splits']=pd.read_csv(out/'reader_check.csv').query("policy=='initial_only'").to_dict('records')
    info['V2_hashes']={str(p):file_sha256(p) for p in [*v2.glob('readers/*/R2_1.pt'),*v2.glob('readers/*/fit.json'),*Path(os.environ['V2']).glob('*.md')]}
    (out/'RUN_MANIFEST.json').write_text(json.dumps(info,indent=2))
    jobs=[];expanded=[]
    for B,kind in [(4,'R1'),(1,'R1'),(2,'R1'),(6,'R1'),(8,'R1'),(4,'R2')]:
      for site in sites:
        for seed in cfg['seeds']:
            meta=next(r for r in info['splits'] if r['center']==site and r['seed']==seed)
            code=hashlib.sha256(json.dumps([cfg,info['dataset'],meta,files],sort_keys=True).encode()).hexdigest()[:12]
            key=f'{site}_{seed}_{kind}_B{B}_{code}'
            jobs.append(dict(task=key,site=site,seed=seed,reader=kind,budget=B,status='pending',attempt=0,worker=-1,seconds=0.))
            methods=['Initial','All','Fixed','Random','BestStatic','Clinical_First','Clinical_Only','HPV_First','Population','CostMatchFixed','CostMatchRandom','M1','M5','mask']
            if B!=4:methods.append('M2')
            if B==4:
                methods+=['M6','M6_pair','M6_fixed']
                if kind=='R1':methods+=['M2','M3','M4','M5_noCK','M0','PPO','One','PPO_World','DIME','PPO_World.Frozen','PPO_World.LegacyFixed','PPO_World.LegacyJoint','PPO_World.LegacyError']
                for start in ['M1','M5']:
                    for arm in (['Frozen','FineTune','Short','Long','LongKL','Full','RobustNoKL','JointWM','GateKL','Ungated'] if kind=='R1' else ['Frozen','Full']):methods.append(start+'.'+arm)
            for m in methods:expanded.append(dict(id=key+'_'+m,task=key,method=m))
    pd.DataFrame(expanded).to_csv(out/'METHOD_PLAN.csv',index=False)
    pd.DataFrame(jobs).to_csv(out/'TASK_STATUS.csv',index=False)
    print(len(jobs),len(expanded))
def clocklog():
    while True:
        with open(out/'logs'/'resources','a') as f:
            print(time.ctime(),subprocess.getoutput("nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu,temperature.gpu --format=csv,noheader; uptime; free -m | head -2; df -h .|tail -1; tail -1 "+str(out/'logs/worker0')+"; tail -1 "+str(out/'logs/worker1')),file=f)
        time.sleep(60)
def worker(card,only=None):
    os.environ['CUDA_VISIBLE_DEVICES']=str(card)
    from .experiment import task
    torch.cuda.set_per_process_memory_fraction(.042)
    table=out/'TASK_STATUS.csv'
    def save(a):
        a.to_csv(priv/'state',index=False);os.replace(priv/'state',table)
    while True:
        with locked():
            a=pd.read_csv(table)
            pending=a[(a.status=='pending')&((a.task==only) if only else True)]
            if pending.empty:return
            idx=pending.index[0];r=a.loc[idx]
            a.loc[idx,['status','attempt','worker']]=['running',r.attempt+1,card];save(a)
        folder=priv/r.task;folder.mkdir(exist_ok=True)
        t=time.time();st='failed';print(time.ctime(),r.task,flush=True)
        try:
            if (folder/'DONE').exists():st='success'
            else:
                torch.cuda.reset_peak_memory_stats()
                task(r.site,int(r.seed),int(r.budget),r.reader,folder,mb=128//(2**int(r.attempt)))
                (folder/'done.tmp').write_text(file_sha256(folder/'evaluation.csv.gz'));os.replace(folder/'done.tmp',folder/'DONE')
                st='success'
        except Exception as e:
            traceback.print_exc()
            if isinstance(e,(AssertionError,FloatingPointError)):st='blocked'
            elif r.attempt<2:st='pending'
            else:st='failed'
        with locked():
            a=pd.read_csv(table);a.loc[idx,['status','seconds']]=[st,float(r.seconds)+time.time()-t];save(a)
        import gc
        gc.collect();torch.cuda.empty_cache()
        print(time.ctime(),r.task,st,flush=True)
        if st in ['blocked','failed']:return
if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='plan':
        if (out/'TASK_STATUS.csv').exists():raise SystemExit('plan exists')
        plan_jobs()
    elif cmd=='smoke':
        from .experiment import task
        folder=priv/'smoke';folder.mkdir(exist_ok=True)
        task('enshi',17,4,'R1',folder,True)
        (folder/'DONE').touch()
    elif cmd=='worker':worker(int(sys.argv[2]))
    elif cmd=='single':worker(int(sys.argv[2]),sys.argv[3])
    elif cmd=='monitor':clocklog()
    elif cmd in ['run','resume']:
        assert (priv/'smoke/DONE').exists()
        assert all(file_sha256(p)==v for p,v in json.load(open(out/'RUN_MANIFEST.json'))['code'].items())
        guard=open(priv/'scheduler','w');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if cmd=='resume':
            a=pd.read_csv(out/'TASK_STATUS.csv');a.loc[a.status.isin(['running','failed']),'status']='pending';a.to_csv(out/'TASK_STATUS.csv',index=False)
        mon=subprocess.Popen([sys.executable,'-m','decision_v3.cli','monitor'])
        workers=[subprocess.Popen([sys.executable,'-u','-m','decision_v3.cli','worker',str(j)],stdout=open(out/'logs'/f'worker{j}','a'),stderr=subprocess.STDOUT) for j in range(2)]
        for p in workers:p.wait()
        mon.terminate()
    elif cmd in ['audit','report']:
        from .report import run
        run(cmd)
