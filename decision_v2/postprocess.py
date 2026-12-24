"""Reproducible decompositions using only aggregates from completed runs."""
from .common import *
def read(name):return pd.read_csv(out/(name+'.csv'))
a=read('utility_decomposition')
a=a.query("stage=='solver' and scenario=='original'").copy()
for label in ['positive','negative']:
    a[label+'_component']=a.positive_loss*2*a.prevalence if label=='positive' else a.negative_loss*(1-a.prevalence)
    for kind in ['macro']:
        avg=a[~a.center.isin(['macro','pooled'])].groupby('method')[label+'_component'].mean()
        a.loc[a.center==kind,label+'_component']=a.loc[a.center==kind,'method'].map(avg)
assert np.allclose(a.positive_component+a.negative_component,a.weighted)
base=a[a.method=='initial_only'].set_index('center')
for k in ['weighted','positive_component','negative_component','cost','utility']:
    a['delta_'+k]=a[k]-a.center.map(base[k])
a.to_csv(out/'loss_attribution.csv',index=False)
d=read('residual_factorial')
assert len(d)==60
d['native']=((d.policy=='joint')&(d.scale=='base'))|((d.policy=='joint_error')&(d.scale=='feedback'))
assert (d[d.native].changed==0).all()
def contrast(z):
    t=z.pivot(index=['center','seed'],columns=['policy','scale'],values='utility')
    scale_only=t['joint','feedback']-t['joint','base']
    strategy_only=t['joint_error','base']-t['joint','base']
    total=t['joint_error','feedback']-t['joint','base']
    return pd.DataFrame(dict(scale_only=scale_only,strategy_only=strategy_only,total=total,interaction=total-scale_only-strategy_only))
z=contrast(d)
z.to_csv(out/'residual_contrasts.csv')
print(z.groupby('center').mean().round(4));print(z.mean())
print(d.groupby(['policy','scale']).mean(numeric_only=True).round(4))
