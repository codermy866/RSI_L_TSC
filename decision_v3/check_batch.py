from .data import *
from .game import probe_mask
for r in pd.read_csv(out/'TASK_STATUS.csv').query("status=='blocked'").itertuples():
    site=r.site;seed=int(r.seed);c,s,d=load(site,seed)
    env=Replay.__new__(Replay);env.c=c;env.kind='R2';env.cache={}
    env.groups,env.models=joblib.load(priv/r.task/'oof.joblib')
    j=s['train'][:6];m=probe_mask(j,4)
    env.state(s['train'],probe_mask(s['train'],4),4)
    cached=env.state(j,m,4);env.cache={}
    clean=env.state(j,m,4)
    c.evidence[j]=np.where(m[:,:,None],c.evidence[j],999.)
    c.labels[j]=1-c.labels[j];env.cache={}
    changed=env.state(j,m,4)
    np.testing.assert_array_equal(clean.x,changed.x)
    print(r.task,'different batch same input',np.abs(cached.x-clean.x).max(),'same batch changed hidden',np.abs(clean.x-changed.x).max())
