from .stats import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from pathlib import Path
import subprocess,zipfile
def rd(name):return pd.read_csv(root/(name+'.csv'))
def table(d):
 def format_value(s):return f'{s:.5f}' if isinstance(s,float) else str(s)
 return '\n'.join(['| '+' | '.join(d.columns)+' |','|'+'---|'*len(d.columns)]+['| '+' | '.join(map(format_value,r))+' |' for r in d.itertuples(index=False,name=None)])
def report():
 from .decompose import decompose
 breakdown=decompose(root)
 main="kind=='fixed' and B==4 and d==2"
 macro=rd('macro');pairs=rd('paired')
 a=macro.query(main);p=pairs[pairs.primary];assert len(p)==5
 g=rd('tasks');assert g.status.eq('success').all() and len(g)==135
 assert g.groupby(['kind','B','d','seed']).n.sum().eq(935).all()
 assert macro.query('B==1').utility.std()<1e-10
 s=g.query(main);assignment=rd('exact_assignment')
 assert assignment.n.sum()==935 and (assignment.real-assignment.relocated-assignment.effect).abs().max()<1e-10
 x=pairs.query("method=='joint' and reference=='hidden'").sort_values(['kind','B','d'])
 selected=(s.selected>0).sum();kept=(s.final>0).sum()
 figdir=root/'figures';figdir.mkdir(exist_ok=True)
 plt.rcParams.update({'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
 def plot(d,labels,name,title):
  fig,ax=plt.subplots(figsize=(8,4.8))
  for lab,r in zip(labels,d.itertuples()):
   col='#146074' if r.estimate>0 else '#a65029'
   ax.plot([r.low,r.high],[lab,lab],c=col,lw=2);ax.scatter(r.estimate,lab,color=col,zorder=3)
  ax.axvline(0,color='#aaa',ls='--');ax.set_title(title,loc='left',weight='bold')
  ax.set_xlabel('Center-equal utility difference with marginal 95% interval')
  fig.tight_layout()
  for ext in ['png','pdf','svg']:fig.savefig(figdir/(name+'.'+ext),dpi=240)
  plt.close(fig)
 plot(p,p.method+' vs '+p.reference,'primary','Disclosing feedback at a common decision point')
 plot(x,[f'{r.kind}   B={r.B}, observed={r.d}' for r in x.itertuples()],'settings','Same controller with visible vs hidden feedback')
 fig,ax=plt.subplots(figsize=(8,4))
 a1=assignment.set_index('site')
 ax.bar(a1.index,a1.effect,color=['#146074' if v>0 else '#a65029' for v in a1.effect]);ax.axhline(0,color='gray')
 ax.set(ylabel='Utility difference',title='Original assignment vs exact-stratum relocation')
 fig.tight_layout()
 for ext in ['png','pdf','svg']:fig.savefig(figdir/('assignment.'+ext),dpi=240)
 plt.close(fig)
 # Verify the retained model decisions and test sets in all 135 settings.
 for site in sites:
  for seed in spec['seeds']:
   c,split,d=load(site,seed)
   for kind,B,depth in spec['settings']:
    f=root/'private'/f'{site}_{seed}_{kind}_{B}_{depth}'
    df=pd.read_parquet(f/'eval.parquet')
    assert set(df.idx)==set(split['test']) and np.array_equal(df.y,c.labels[df.idx])
    assert df.groupby('method').size().eq(len(split['test'])).all()
    assert not df.isna().any().any()
    assert (f/'model.pt').exists() or B==1
    if B!=1:
     j=df[df.method=='joint'];r=df[df.method=='permuted']
     assert np.allclose(j[~j.eligible].utility,r[~r.eligible].utility)
 e=assignment.effect.mean()
 doc=f"""# V5 反馈内容的独立决策价值

主场景取前两项，支付四项总成本 0.1，每人只在第二项后选择一次。所有比较共用原始患者、合法服务、初始计划和终局风险读出器。blind 与 joint 分别训练，hidden 和 joint 使用完全相同权重。所有效用均为负加权对数损失减查询成本，越高越好。候选树外的收益无法识别。

## 同权重反馈导致的改变

{table(breakdown.reset_index())}

先在同人同种子内分别累计改好与改坏的效用，再对患者、种子和中心平均。positive 和 negative 是对总体平均效用的贡献，二者之和为 net。

## 五项预先锁定比较

{table(p[['method','reference','estimate','low','high','holm','positive','without_wuda','pooled']])}

positive 指五中心中效用差为正的数量。先按人平均三个种子，再对中心等权。中心和类别内配对重采患者 2000 次，边际 95% 区间，五项双侧近似检验作 Holm 校正。区间只针对固定中心与冻结预测。患者加权见 pooled。

{table(p[['method','reference']+sites])}

## 主场景

{table(a[['method','utility','loss','switch','change','regret','auroc','auprc','seed_sd']])}

switch 相对 KEEP 的改动率，change 相对同权重屏蔽反馈时的选择变化率。regret 为事后最优后缀与当前选择之差。oracle 是档案上界，不能部署。random 按四种后缀等概率抽取。主设置有 {selected}/15 项进入确认，{kept}/15 项保留残差更新。其余自动回退 blind。

## 同权重反馈揭示对照

{table(x[['kind','B','d','estimate','low','high','positive','without_wuda']])}

B1 无后续决策。固定顺序、OCT 优先与初始 M5 排序分别检验不同前缀。扩展设置均为探索性。同一患者多次出现，不构成独立复制。

## 匹配与行动重分配

主置换在同中心、初始有效标志、相同可用集合与前缀以及标准化年龄半单位箱内置换 64 次。无供体者保留自身且贡献零差值。仅可匹配患者的结果另列于 paired.csv。

{table(pairs.query(main+" and subset=='eligible'")[['method','reference','n','estimate','low','high']])}

更严格的诊断要求三个种子的全部盲态特征精确相等，{int(assignment.eligible.sum())}/935 人有其他可交换对象。重分配不改变各后缀频数，原分配减均匀重分配的中心等权差为 {e:+.6f}。行列中心化的精确标准差与 2000 次置换模拟对照。reference_p 仅为固定档案随机分配参照。

{table(assignment[['site','n','eligible','effect','matched','movement','assignment_sd','mc_sd','vs_hindsight_blind']])}

## 独立探针

补充逻辑回归预测病理和岭回归预测后缀效用差，两者仅在 train 拟合。AUROC 和效用增量越高越好，普通对数损失和收益差 MSE 增量越低越好。八项诊断单独校正。

{table(rd('probe_contrasts'))}

## 审计

所有 135 个任务均已检查测试集、预算、标签、事后上界、确认回退、单例置换和完整性哈希。模型决策另经隐藏证据及标签扰动复验。历史 LOCO 中心已参与前期探索。结论只限当前生成器、读出器和档案，不作临床推断或新中心确证。见 reports/v5/IDENTIFICATION.md 的识别假设与证明。
"""
 (root/'FINAL_REPORT.md').write_text(doc)
 meta=dict(git=subprocess.getoutput('git rev-parse HEAD'),torch=torch.__version__,cuda=torch.version.cuda,plan=spec,data=file_sha256(os.environ['DATA']),tasks=len(g),files={str(p):file_sha256(p) for pat in ['decision_v5/*.py','results/v5/*.csv','results/v5/figures/*','results/v5/*.md'] for p in Path().glob(pat)})
 (root/'manifest.json').write_text(json.dumps(meta,indent=2))
 with zipfile.ZipFile(root/'V5_aggregate.zip','w',zipfile.ZIP_DEFLATED) as z:
  for pat in ['reports/v5/*.md','results/v5/*.md','results/v5/*.csv','results/v5/manifest.json','results/v5/figures/*']:
   for path in Path().glob(pat):
    if path.suffix=='.csv':assert not set(path.open().readline().strip().split(','))&{'idx','patient_id','y','actions','prob'}
    z.write(path)
 with zipfile.ZipFile(root/'V5_aggregate.zip') as z:assert z.testzip() is None
 print('validated',len(g),len(meta['files']))
if __name__=='__main__':report()
