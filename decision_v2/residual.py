"""Freeze final archived policies and switch only the scale vector during replay."""
from .common import *
from rsi_tsc.replay import CaseReplay
from rsi_tsc.solver import Solver,execute
from rsi_tsc.world import Dynamics,Planner
from rsi_tsc.improver import POOL
from sb3_contrib import MaskablePPO
import joblib,torch
torch.set_num_threads(1)
rows=[]
for path,h,c,s in folds('rsi6'):
    seed=h['args']['seed'];site=h['args']['holdout']
    reader=joblib.load(path/'reader.joblib')
    env=CaseReplay(c,reader,s['test'],4,h['config'])
    logs=json.loads((path/'evolution.json').read_text())
    ck=torch.load(path/'world.pt',map_location='cpu',weights_only=True)
    net=Dynamics(c.initial.shape[1]+61,20);net.load_state_dict(ck['state']);net.eval()
    archived={(r['method'],r['patient_id']):r for r in map(json.loads,(path/'traces.jsonl').read_text().splitlines()) if r['method'] in ['joint6','joint_error6']}
    scalers=[ck['scale'],torch.tensor(logs['joint_error'][-1]['world_feedback']['scale'])]
    for k,scale in enumerate(scalers):
        planner=Planner(net,scale,ck['support'],2,seed,16)
        for idx,arm in enumerate(['joint','joint_error']):
            mod=MaskablePPO.load(path/(arm+'6.zip'),device='cpu')
            solver=Solver(mod,None,1.,planner)
            rule=logs[arm][-1]['selected']
            results=[]
            for i in s['test']:
                row,_=execute(env,i,solver,POOL[rule] if rule is not None else None)
                ref=archived[arm+'6',c.ids[i]]
                acts=[t['action'] for t in row['trace']]
                delta=acts!=[t['action'] for t in ref['trace']]
                loss=probability_loss(c.labels[i],row['probability'],2)
                results.append(dict(changed=delta,calls=row['calls'],loss=loss,utility=-loss-.025*row['calls'],colpo=sum(x.startswith('colpo') for x in acts)))
            rows.append(dict(center=site,seed=seed,policy=arm,scale=['base','feedback'][k],**pd.DataFrame(results).mean().to_dict()))
    print(site,seed,flush=True)
pd.DataFrame(rows).to_csv(out/'residual_factorial.csv',index=False)
