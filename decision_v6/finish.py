from .statistics import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import zipfile,subprocess

def extras():
 rng=np.random.default_rng(17)
 outside=pd.read_parquet(P/'outside.parquet')
 rows=[]
 for m in ['M0','M1']:
  samples_by_site=[]
  for site,d in outside.groupby('site'):
   a=d.pivot(index='idx',columns='method',values='utility')
   z=(a.M6-a[m]).to_numpy()
   assert np.isfinite(z).all()
   samples_by_site.append(np.r_[z.mean(),rng.choice(z,(2000,len(z))).mean(1)])
  v=np.mean(samples_by_site,0)
  rows.append(dict(reference=m,estimate=v[0],low=np.quantile(v[1:],.025),high=np.quantile(v[1:],.975)))
 save(pd.DataFrame(rows),'outside_ci')
 data=[]
 for site,seed in itertools.product(sites,spec['seeds']):
  d=pd.read_parquet(folder(site,seed)/'A1/case.parquet')
  d.point-=7
  data.append(d.assign(site=site))
 q=pd.concat(data)
 for key in ['point','clinical']:
  b=q.groupby(['site',key,'idx'])['diff'].mean().groupby(level=[0,1]).mean().unstack(0)
  b['macro']=b.mean(axis=1);save(b.reset_index(),'by_'+key)
 save(q.groupby('site').margin.quantile([.1,.5,.9,.99]).rename('margin').reset_index(),'margin')
 x=read('tasks')
 assert len(x)==105 and x.groupby(['condition','site','seed']).ngroups==105 and x.status.eq('success').all()
 assert len(read('center'))==560 and len(read('forest'))==20 and len(read('controls'))==9
 assert len(read('outside'))==55 and len(read('latency'))==7
 s=read('selection')
 s['modality']=s.action.str.replace(r'^(oct|colpo)_.*',r'\1',regex=True)
 save(s.groupby(['site','seed','method','modality']).rate.sum().groupby(level=[2,3]).mean().reset_index(),'mix')
def plots():
 figdir=Path('figures/v6');figdir.mkdir(exist_ok=True,parents=True)
 plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
 def emit(j):
  plt.tight_layout()
  for ext in ['pdf','svg','png']:plt.savefig(figdir/f'Figure{j}.{ext}',dpi=220,bbox_inches='tight')
  plt.close()
 def flow(j,title,labels):
  fig,ax=plt.subplots(figsize=(10,2.35));ax.axis('off');ax.set_title(title,loc='left',weight='bold')
  for i,label in enumerate(labels):
   ax.text(.125+i*.25,.52,label,ha='center',va='center',color='white',linespacing=1.6,bbox=dict(boxstyle='round,pad=.75',fc=['#163650','#146c72','#986027','#385588'][i],ec='none'))
   if i:ax.annotate('',(.25*i+.031,.52),(.25*i-.031,.52),arrowprops=dict(arrowstyle='->'))
  emit(j)
 flow(1,'A1   |   One request per starting point, clustered by patient',['935 patients\n5 hospitals','1 OCT site\n10 frames','15 or 16 legal\nnext services','One query\nPrice 0.025'])
 flow(4,'M6   |   Source supervision and single-request inference',['Source only\nOOF blind fit','Shared menus\nExchange residual','Innovation score\nSubtract zero input','Blind + update\nLegal argmax'])
 z=read('heat').pivot_table(index='point',columns='service',values='gross')
 z=z[sorted(z.columns)]
 fig,ax=plt.subplots(figsize=(10,4));lim=np.nanmax(np.abs(z.values))
 im=ax.imshow(z,cmap='RdBu',vmin=-lim,vmax=lim,aspect='auto')
 ax.set_xticks(range(len(z.columns)),z.columns,rotation=55,ha='right');ax.set_yticks(range(12),range(1,13));ax.set_ylabel('Initial OCT site')
 ax.set_title('Mean weighted loss reduction   |   blank cells already observed')
 fig.colorbar(im);emit(2)
 q=pd.read_parquet(P/'oct_difference.parquet')
 fig,ax=plt.subplots(figsize=(7,3.5))
 ax.boxplot([q.loc[q.site==s,'diff'] for s in sites],showfliers=False)
 ax.set_xticks(range(1,6),sites);ax.axhline(0,color='#ba5025',ls='--')
 ax.set_ylabel('OCT minus colposcopy');ax.set_title('Patient mean gross gain difference   |   outliers hidden');emit(3)
 u=read('center').query("condition=='A1'").pivot(index='site',columns='method',values='utility').loc[sites]
 fig,ax=plt.subplots(figsize=(8,4))
 for m in ['M1','M6','Permuted']:ax.plot(sites,u[m],marker='o',label=m)
 ax.legend();ax.set_ylabel('Utility');ax.set_title('A1   |   Blind, observed and matched donor feedback');emit(5)
 f=read('forest')
 fig,axes=plt.subplots(1,2,figsize=(10,3.6),sharey=True)
 for ax,m in zip(axes,['M1','Relocated']):
  v=f[f.reference==m].set_index('site').loc[sites]
  ax.errorbar(v.estimate,sites,xerr=[v.estimate-v.low,v.high-v.estimate],fmt='o',capsize=3,color='#146c72')
  ax.axvline(0,color='grey',ls='--');ax.set_title('M6 minus '+m);ax.set_xlabel('Utility difference with 95% CI')
 emit(6)
 d=read('cost').query("condition=='A1' and price!='heterogeneous'").groupby(['method','price']).mean(numeric_only=True)
 fig,ax=plt.subplots(figsize=(6,3.5))
 for m,g in d.groupby(level=0):
  ax.plot(g.cost,g.utility,'o-',label=m)
 ax.legend();ax.set(xlabel='Mean simulated cost',ylabel='Utility',title='Optional stopping   |   uniform prices');emit(7)
def package():
 docs=Path('reports/v6')
 files=list(docs.glob('*.md'))+list(Path('theory/v6').glob('*.md'))+[Path('configs/v6/protocol.json')]
 files+=[Path(f'figures/v6/Figure{i}.{ext}') for i in range(1,8) for ext in ['svg','pdf','png']]
 files+=[R/(s+'.csv') for s in 'risk_shift initial by_clinical by_point center controls correlation cost crossmodality exchange forest heat interaction latency macro margin menu_coverage mix outside outside_ci paired pooled prefix_distribution seed selection service_availability splits tasks v5'.split()]
 assert len(list(docs.glob('[01]*.md')))==10
 manifest=dict(snapshot=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),torch=torch.__version__,sha256={str(p.resolve().relative_to(Path.cwd())):file_sha256(p) for p in files})
 (R/'manifest.json').write_text(json.dumps(manifest,indent=2))
 with zipfile.ZipFile(R/'v6_aggregate.zip','w',zipfile.ZIP_DEFLATED) as z:
  for p in files+[R/'manifest.json']:z.write(p,p.resolve().relative_to(Path.cwd()))
 with zipfile.ZipFile(R/'v6_aggregate.zip') as z:assert z.testzip() is None
if __name__=='__main__':
 extras();plots();package()
