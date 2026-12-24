from .common import *
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import joblib
from rsi_tsc.replay import observed_features
rows=[];steps=[];tail=[]
for path,h,c,s in folds():
    seed=h['args']['seed'];site=h['args']['holdout']
    rd=joblib.load(path/'reader.joblib')
    for split in ['train','confirm','test']:
        ix=s[split];y=c.labels[ix]
        for label,m in [('initial',np.zeros_like(c.available[ix])),('all',c.available[ix])]:
            p=rd.predict_proba(observed_features(c,ix,m))[:,1]
            rows.append(dict(holdout=site,seed=seed,split=split,state=label,prevalence=y.mean(),auroc=roc_auc_score(y,p),mean_p=p.mean(),ll=probability_loss(y,p,1).mean(),weighted=probability_loss(y,p,2).mean(),extreme=np.mean((p<.05)|(p>.95)),confident_wrong=np.mean(((p<.05)&(y==1))|((p>.95)&(y==0))),l1_ratio=rd[-1].l1_ratio,C=rd[-1].C))
    for r in map(json.loads,(path/'traces.jsonl').read_text().splitlines()):
        if r['scenario']!='original':continue
        y=r['cin2_plus'];p=r['probability'];loss=probability_loss(y,p,2)
        tail.append(dict(center=site,seed=seed,method=r['method'],loss=loss,wrong=int((p<.05 and y==1) or (p>.95 and y==0)),wrong_loss=loss*int((p<.05 and y==1) or (p>.95 and y==0))))
        run=[]
        for t in r['trace']:
            if t['action'].startswith('colpo'):
                run.append(probability_loss(y,t['before'],2)-probability_loss(y,t['after'],2)-.025)
                if len(run)==3:steps.append(dict(center=site,seed=seed,method=r['method'],first=run[0],second=run[1],third=run[2]))
            else:run=[]
pd.DataFrame(rows).to_csv(out/'reader_shift.csv',index=False)
t=pd.DataFrame(tail).groupby(['method','center']).agg(n=('wrong','size'),wrong=('wrong','sum'),wrong_loss=('wrong_loss','sum'),loss=('loss','sum'))
t['share']=t.wrong_loss/t.loss
t.to_csv(out/'extreme_errors.csv')
pd.DataFrame(steps).groupby(['method','center']).agg(n=('first','size'),first=('first','mean'),second=('second','mean'),third=('third','mean')).to_csv(out/'matched_streak.csv')
