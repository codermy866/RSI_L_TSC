from .stats import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pathlib import Path
import subprocess
figs=Path('figures/v4');figs.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'pdf.fonttype':42,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
def read(k):return pd.read_csv(D/(k+'.csv'))
def finish(fig,name):
 fig.tight_layout()
 for ext in ['pdf','png','svg']:fig.savefig(figs/(name+'.'+ext),dpi=240,bbox_inches='tight')
 plt.close(fig)
def architecture():
 fig,ax=plt.subplots(figsize=(12,5));ax.set_xlim(0,12);ax.set_ylim(0,5);ax.axis('off')
 def box(x,y,a,b,c):
  ax.add_patch(FancyBboxPatch((x,y),2.4,1,boxstyle='round,pad=.07',facecolor=c,edgecolor='none'))
  ax.text(x+1.2,y+.66,a,ha='center',weight='bold',color='white');ax.text(x+1.2,y+.28,b,ha='center',fontsize=9,color='white')
 def arrow(x,y,u,v):
  ax.annotate('',(u,v),(x,y),arrowprops={'arrowstyle':'->','lw':1.6,'color':'#40566b'})
 for j,(a,b) in enumerate([('Service registry','Legal calls & costs'),('Visible history','Reader, budget, suffix'),('Plan comparison','Pair score & spread'),('Controller','Keep / change / stop')]):
  box(.2+3*j,3.3,a,b,'#195676')
  if j:arrow(3*j-.32,3.8,3*j+.10,3.8)
 for j,(a,b) in enumerate([('Replay scorer','Outcomes, legal tails'),('Paired labels','Terminal utility gap'),('Policy update','Regret & KL'),('Source checks','Confirm or roll back')]):
  box(.2+3*j,.6,a,b,'#247669')
  if j:arrow(3*j-.32,1.1,3*j+.10,1.1)
 arrow(10.4,3.2,10.4,2.55);arrow(10.4,2.55,4.4,2.55);arrow(4.4,2.55,4.4,3.2)
 ax.text(7.4,2.72,'Acquire one observation, then repeat',ha='center')
 ax.text(.2,4.65,'Execution   /   frozen parameters',weight='bold',color='#195676')
 ax.text(.2,1.96,'Offline learning only   /   no pathology at inference',weight='bold',color='#247669')
 finish(fig,'01_architecture')
def plot():
 architecture()
 m=read('macro').query("mode=='main' and budget==4 and condition=='clean' and price==0")
 q=m.query('strict').set_index('method').loc[['P0','P1','P2','P3','P4','P5','P6','A1','A2','A3','A4','A5']]
 fig,ax=plt.subplots(1,2,figsize=(11,4))
 q[['replan','change']].plot.bar(ax=ax[0],rot=0,color=['#195676','#df8833'])
 q[['over','under']].plot.bar(ax=ax[1],rot=0,color=['#ab4340','#247669'])
 ax[0].set_title('Requests and actual changes per patient');ax[1].set_title('Local regret per patient')
 finish(fig,'02_behavior')
 q=read('effect_error_bin')
 fig,ax=plt.subplots(figsize=(6,4))
 ax.plot(q.error,q.harmful,'o-',color='#ab4340');ax.set(xlabel='Mean absolute logit transition error by quartile',ylabel='Harmful switches / opportunities',title='Always replan  ·  four calls  ·  pooled events')
 finish(fig,'03_error')
 fig,axes=plt.subplots(1,2,figsize=(10,4))
 for st,ax in zip([True,False],axes):
  a=m[m.strict==st].set_index('method')
  for k in ['A4','A5','trigger','execution','world','alternate']:
   ax.plot(range(7),[a.loc['A2','utility']]+[a.loc[k+'_'+str(j),'utility'] for j in range(1,7)],marker='.',label=k)
  ax.set(title='Fixed calls' if st else 'STOP allowed',xlabel='Round before confirmation',ylabel='Macro utility')
 axes[1].legend(loc='center left',bbox_to_anchor=(1,0.5))
 finish(fig,'04_evolution')
 h=read('horizon').query("~contrast.str.contains('interaction')",engine='python').sort_values('effect')
 fig,ax=plt.subplots(figsize=(7,4))
 ax.errorbar(h.effect,h.contrast,xerr=[h.effect-h.low,h.high-h.effect],fmt='o',color='#195676',capsize=4)
 ax.axvline(0,ls='--',color='grey');ax.set(xlabel='Adaptive minus committed utility, marginal 95% interval',title='Commitment horizon and suffix generator')
 finish(fig,'05_horizon')
 fig,ax=plt.subplots(figsize=(7,4))
 for name,t in read('macro').query("mode=='main' and strict and condition=='clean' and price==0 and method in ['A2','P0','P1','P3']").groupby('method'):
  ax.plot(t.budget,t.utility,'o-',label=name)
 ax.set(xticks=[1,2,4,6,8],xlabel='Budget',ylabel='Macro utility',title='Budget-specific generators');ax.legend()
 finish(fig,'06_budget')
def finish_all():
 jobs=read('tasks');assert len(jobs)==90 and jobs.status.eq('success').all()
 def join(file):
  files=list((D/'private').glob('main_*_4/'+file));assert len(files)==15
  return pd.concat([pd.read_parquet(f) if file.endswith('parquet') else pd.read_csv(f) for f in files])
 from .vision_stats import extra_stats
 extra_stats();save(join('null.csv'),'null_control')
 save(join('extra.csv'),'safety');save(join('service_cost.csv'),'service_cost')
 save(join('direct.parquet').groupby(['strict','method','center'],as_index=False)[metrics[:-1]].mean(),'direct')
 g=read('acceptance');assert len(g)==540
 gate=g.groupby('arm').accepted.sum().to_frame()
 for key in ['selected','retained']:gate[key]=g[g['round']==1].groupby('arm')[key].apply(lambda x:(x>0).sum())
 save(gate.reset_index(),'gate_counts')
 q=read('center').query("mode=='main' and budget==4 and condition=='clean' and price==0")
 ref=q.query("method=='A2'")[['strict','center','utility']].rename(columns={'utility':'base'})
 q=q.merge(ref);q['degraded']=q.utility<q.base-1e-9
 save(q.groupby(['strict','method']).agg(degradation=('degraded','mean'),worst=('utility','min')).reset_index(),'transfer')
 v=read('macro').query("mode=='vision' and price==0")
 assert len(v)==70
 save(v,'vision')
 logs=[list(map(float,l.split())) for k in '01' for l in (D/'logs'/('scan'+k)).read_text().splitlines() if len(l.split())==5 and l.split()[0].isdigit()]
 assert sum(x[1] for x in logs)==112200
 save(pd.DataFrame(logs,columns=['offset','frames','device_seconds','elapsed','peak_bytes']),'scan_times')
 plot()
 report=dict(code=subprocess.getoutput('git rev-parse HEAD'),python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,devices=subprocess.getoutput('nvidia-smi --query-gpu=index,name,memory.total --format=csv'),dataset=file_sha256(os.environ['DATA']),tasks=len(jobs),rows=int(jobs.rows.sum()),plan=json.load(open('configs/v4/plan.json')),hashes={str(p):file_sha256(p) for pat in ['decision_v4/*.py','results/v4/*.csv','figures/v4/*','results/*.parquet','results/*.csv'] for p in Path('.').glob(pat)})
 (D/'manifest.json').write_text(json.dumps(report,indent=2))
 print('audited',len(jobs),jobs.rows.sum(),len(report['hashes']))
if __name__=='__main__':finish_all()
