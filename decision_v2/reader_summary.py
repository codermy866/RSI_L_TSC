from .common import *
config=['reader','weight','calibration']
paths=sorted((work/'readers').glob('*/DONE'))
assert len(paths)==15
selected=[];tests=[];source=[];coeff=[]
for path in paths:
    d=pd.read_csv(path.parent/'predictions.csv.gz')
    assert d.split.isin(['confirm','test']).all()
    src=d.query("split=='confirm' and policy in ['fixed_order','random']").copy()
    assert not (src.center==src.holdout).any()
    src['loss']=probability_loss(src.y.to_numpy(),src.p.to_numpy(),1)
    src['brier']=(src.p-src.y)**2
    src['weighted']=probability_loss(src.y.to_numpy(),src.p.to_numpy(),2)
    score=src.groupby(config,as_index=False)[['loss','brier','weighted']].mean().sort_values('loss')
    score['chosen']=score.loss==score.loss.min()
    score['holdout']=src.holdout.iloc[0];score['seed']=src.seed.iloc[0]
    source.append(score)
    chosen=score.iloc[0]
    test=d.query("split=='test'").copy()
    assert (test.center==test.holdout).all()
    assert not test.duplicated(config+['policy','id']).any()
    assert test.groupby('id').size().eq(80).all()
    tests.append(test)
    sub=test[(test[config]==chosen[config]).all(axis=1)].copy()
    sub['reader']='source_selected';sub['weight']=0;sub['calibration']='nested'
    selected.append(sub)
    for log in json.loads((path.parent/'fit.json').read_text())['fits']:
        coeff.append(dict(holdout=chosen.holdout,seed=chosen.seed,**log))
s=pd.concat(source)
s.to_csv(out/'source_selection.csv',index=False)
pd.DataFrame(coeff).to_csv(out/'reader_fits.csv',index=False)
print(s.groupby(config)[['loss','brier','weighted','chosen']].mean().sort_values('loss').round(4))
allrows=pd.concat(tests+selected,ignore_index=True)
assert allrows.groupby(config+['id','policy']).seed.nunique().eq(3).all()
a,b,f=aggregate(allrows,config+['policy'])
a.to_csv(out/'reader_comparison.csv',index=False)
b.to_csv(out/'reader_extremes.csv',index=False)
f.to_csv(out/'reader_calibration.csv',index=False)
# Partial states only. Uncertainty across patients, with all three seeds and both policies paired.
x=allrows.query("policy in ['fixed_order','random']").copy()
x['ll']=probability_loss(x.y.to_numpy(),x.p.to_numpy(),1)
x['wl']=probability_loss(x.y.to_numpy(),x.p.to_numpy(),2)
intervals=[]
for col in ['ll','wl']:
    mat=x.groupby(['center','y','id']+config)[col].mean().unstack(config)
    assert len(mat)==935 and mat.notna().all().all()
    diff=mat.to_numpy()-mat[('R0',1,'raw')].to_numpy()[:,None]
    rng=np.random.default_rng(2026)
    counts=np.zeros((2000,len(mat)))
    for ix in mat.groupby(level=[0,1]).indices.values():
        counts[:,ix]=rng.multinomial(len(ix),np.ones(len(ix))/len(ix),size=2000)
    wt=mat.groupby(level=0).transform('size').to_numpy()
    draws=(counts/wt)@diff/5
    for j,variant in enumerate(mat.columns):
        lo,hi=np.quantile(draws[:,j],[.025,.975])
        intervals.append(dict(**dict(zip(config,variant)),loss=col,estimate=np.mean(diff[:,j]/wt)*len(mat)/5,low=lo,high=hi))
pd.DataFrame(intervals).to_csv(out/'paired_reader_loss.csv',index=False)
