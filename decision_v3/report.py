from .stats import *
import zipfile,subprocess,time

def check_npz(folder,r,ids,c):
    count=0;traces=0
    for f in folder.glob('*_*_*_*_*.npz'):
        with np.load(f) as ar:
            if 'actions' not in ar:continue
            a=ar['actions'];i=ar['i'];calls=ar['calls']
            assert set(i)==set(ids)
            assert ((a>=-1)&(a<=20)).all()
            assert not np.any((a[:,:-1]==20)&(a[:,1:]>=0))
            assert not np.any((a[:,:-1]==-1)&(a[:,1:]>=0))
            valid=(a>=0)&(a<20)
            assert np.all(calls==valid.sum(1)) and np.all(calls<=r.budget)
            assert np.all(c.available[i[:,None],a.clip(0,19)]|~valid)
            assert np.all((np.where(valid,bits[a.clip(0,19)],0).sum(1))==np.bitwise_or.reduce(np.where(valid,bits[a.clip(0,19)],0),1))
            if '_strict_' in f.name:assert np.all(calls==r.budget)
            count+=1;traces+=len(i)
    return count,traces

def audit_task(r,full=True):
    folder=priv/r.task
    h=json.loads((folder/'FROZEN.json').read_text())
    assert not h['smoke'] and h['identity_error']<1e-9 and h['minK']>=-1e-10
    assert (folder/'DONE').read_text()==file_sha256(folder/'evaluation.csv.gz')
    c,s,d=load(r.site,int(r.seed))
    ev=pd.read_csv(folder/'evaluation.csv.gz')
    assert set(ev.idx)==set(s['test'])
    assert np.array_equal(ev.y,c.labels[ev.idx])
    assert np.allclose(ev.utility,-ev.loss-.025*ev.calls)
    assert np.allclose(ev[['HPV','TCT','OCT','Colpo']].sum(1),ev.calls)
    assert ev[ev.protocol=='strict'].calls.eq(r.budget).all()
    assert ev[ev.protocol!='outside'].calls.le(r.budget).all()
    assert np.isfinite(ev[['p','utility','loss']]).all().all()
    ev.loc[ev.status=='final','round']=-1
    ev.loc[ev.status=='selected','round']=-2
    ev['center']=r.site;ev['seed']=r.seed;ev['budget']=r.budget;ev['reader']=r.reader
    assert not ev.duplicated(keys+['idx']).any()
    assert ev.groupby(keys).size().eq(h['n']).all()
    found=set((a if k=='A' else k+'.'+a) for k,a in ev[['start','method']].drop_duplicates().values)
    plan=pd.read_csv(out/'METHOD_PLAN.csv');expected=set(plan.loc[plan.task==r.task,'method'])
    assert found==expected,(r.task,found-expected,expected-found)
    with np.load(folder/'states.npz') as st:
        assert set(st['i'])==set(s['train'])
        assert np.isfinite(st['G']).all() and st['K'].min()>=-1e-10
        assert not np.any(st['m']&st['legal'])
    checks=dict(task=r.task,methods=len(found),n=h['n'],rows=len(ev),states=h['states'],identity_error=h['identity_error'],minK=h['minK'],threshold=h['threshold'],static=h['static'],target_calls=h['target_calls'],hpv_colpo=h['hpv_colpo'])
    if full:
        n,total=check_npz(folder,r,s['test'],c)
        checks.update(trajectory_files=n,trajectories=total)
    if r.budget==4:
        log=pd.read_csv(folder/'acceptance.csv')
        assert log.groupby(['start','arm']).size().eq(6).all()
        for (base,arm),g in log.groupby(['start','arm']):
            dr=folder/(arm if base=='PPO_World' else base+'_'+arm)
            assert len(list(dr.glob('round*.pt')))==6
            if base=='PPO_World':continue
            assert len(list(dr.glob('branches*.npz')))==6
            if arm in ['Full','RobustNoKL','GateKL','JointWM']:
                assert (g.accepted==((g.verify>0)&(g.worst_verify>=-.02)&g.within.astype(bool))).all()
                assert not ((g.final>0)&(g.lower<=0)).any()
            sub=ev[(ev.start==base)&(ev.protocol=='sample')]
            def prediction(a):return a.sort_values('idx')[['p','calls','utility']].values
            prev=prediction(sub[sub.method=='Frozen'])
            for k in range(1,7):
                dep=sub[(sub.method==arm)&(sub['round']==k)&(sub.status=='deployed')]
                cand=sub[(sub.method==arm)&(sub['round']==k)&(sub.status=='candidate')]
                kept=bool(g[g['round']==k].accepted.iloc[0])
                assert np.allclose(prediction(dep),prediction(cand) if kept else prev,atol=1e-6)
                prev=prediction(dep)
            final=int(g.final.iloc[0])
            ref=sub[sub.method=='Frozen'] if final==0 else sub[(sub.method==arm)&(sub['round']==final)&(sub.status=='deployed')]
            assert np.allclose(prediction(ref),prediction(sub[(sub.method==arm)&(sub.status=='final')]),atol=1e-6)
    return ev,checks

def collect(full=True):
    status=pd.read_csv(out/'TASK_STATUS.csv')
    assert len(status)==90 and status.status.eq('success').all()
    manifest=json.loads((out/'RUN_MANIFEST.json').read_text())
    assert all(file_sha256(k)==v for k,v in manifest['code'].items())
    assert all(file_sha256(k)==v for k,v in manifest['V2_hashes'].items())
    assert manifest['dataset']==file_sha256(os.environ['DATA'])
    plan=pd.read_csv(out/'METHOD_PLAN.csv')
    plan.merge(status[['task','status']],on='task').to_csv(out/'method_status.csv',index=False)
    tables={};allrows=[];check=[];cost=[]
    for j,r in enumerate(status.itertuples()):
        f=priv/r.task
        ev,summary=audit_task(r,full)
        allrows.append(ev);check.append(summary)
        tag=dict(reader=r.reader,center=r.site,seed=r.seed,budget=r.budget)
        for src,name in [('mechanism','mechanism'),('ranking','action_ranking'),('diagnostics','transition'),('acceptance','acceptance'),('interactions','interactions')]:
            if (f/(src+'.csv')).exists():
                tab=pd.read_csv(f/(src+'.csv'))
                if src=='mechanism':tab=tab.rename(columns={'source':'source_center'})
                tables.setdefault(name,[]).append(tab.assign(**tag))
        for p in f.rglob('costs.jsonl'):
            for line in p.read_text().splitlines():
                x=json.loads(line)
                if x['method']=='run':x['method']=p.parent.name
                cost.append({**tag,**x})
        if j%5==0:print('verified',j+1,flush=True)
    for name,data in tables.items():
        table=pd.concat(data,ignore_index=True)
        table.to_csv(out/(name+'.csv'),index=False)
    pd.DataFrame(check).to_csv(out/'integrity.csv',index=False)
    pd.DataFrame(cost).to_csv(out/'costs.csv',index=False)
    return pd.concat(allrows,ignore_index=True)
def run(cmd):
    df=collect(True)
    print('collected',len(df),flush=True)
    mat,sums=summarize(df)
    print('summarized',len(sums),flush=True)
    A=sums[sums.start=='A']
    A[A.budget==4].to_csv(out/'solver.csv',index=False)
    A.to_csv(out/'budget.csv',index=False)
    A[A.method.isin(['M5','M6','M6_pair','M6_fixed'])].to_csv(out/'planning.csv',index=False)
    sums[sums.start!='A'].to_csv(out/'rsi_rounds.csv',index=False)
    by=pd.read_csv(out/'by_center.csv')
    d=by[by.start!='A'].copy()
    ref=d[d.method=='Frozen'][['reader','center','start','protocol','utility']].rename(columns={'utility':'frozen'})
    d=d.merge(ref,on=['reader','center','start','protocol'])
    d['delta']=d.utility-d.frozen
    d['negative']=d.delta< -1e-9
    d['cumulative']=d.sort_values('round').groupby(['center','reader','start','protocol','method','status']).utility.cumsum()
    d.to_csv(out/'transfer.csv',index=False)
    bootstrap(mat)
    print('bootstrap complete',flush=True)
    if cmd=='report':
        from .plots import figures
        figures()
        from .deliver import deliver
        deliver()
