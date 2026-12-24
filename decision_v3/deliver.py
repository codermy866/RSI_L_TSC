from .data import *
import subprocess,zipfile
from PIL import Image
def read(n):return pd.read_csv(out/(n+'.csv'))
def table(x):
    def fmt(v):
        if pd.isna(v):return '—'
        if isinstance(v,float):return f'{v:.5f}'
        return str(v)
    return '\n'.join(['| '+' | '.join(x.columns)+' |','|'+'---|'*len(x.columns)]+['| '+' | '.join(map(fmt,r))+' |' for r in x.itertuples(index=False,name=None)])
def deliver():
    rev=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    status=read('TASK_STATUS')
    checks=read('integrity')
    assert len(status)==90 and status.status.eq('success').all() and len(checks)==90
    assert checks.methods.sum()==len(read('method_status'))
    base=status.query("reader=='R1' and budget==4")
    equal=[]
    for r in base.itertuples():
        for start in ['M1','M5']:
            with np.load(priv/r.task/(start+'_Full')/'branches1.npz') as a,np.load(priv/r.task/(start+'_FineTune')/'branches1.npz') as b:
                assert all(np.array_equal(a[k],b[k]) for k in a)
                equal.append(dict(center=r.site,seed=r.seed,start=start,states=len(a['i']),branches=len(a['row'])+len(a['i']),identical=True))
    pd.DataFrame(equal).to_csv(out/'matched_replay.csv',index=False)
    core="reader=='R1' and budget==4"
    main=core+" and aggregation=='macro'"
    a=read('solver').query(main+" and protocol=='stop'").sort_values('utility',ascending=False)
    s=read('solver').query(main+" and protocol=='strict'").sort_values('utility',ascending=False)
    m=read('mechanism').query(core+" and strata=='mod'").groupby('mod')[['C','K','G','correct','var_d','wrong']].mean().reset_index()
    t=read('transition').query(core).groupby('method').mean(numeric_only=True).drop(columns=['budget','seed']).reset_index()
    ranking=read('action_ranking').query(core).groupby('method')[['rho','tau','top1','regret','undefined']].mean().reset_index()
    p=read('paired_differences').query(core+" and metric=='utility'").copy()
    p['wins']=(p[sites]>1e-9).sum(axis=1)
    b=read('rsi_rounds').query(main)
    final=b.query("protocol=='sample' and (status=='final' or method=='Frozen')")
    acc=read('acceptance').query("arm=='Full'").copy()
    acc['poor_mean']=acc.verify<=0
    acc['poor_worst']=acc.worst_verify<-.02
    acc['selected']=(acc.chosen>0)&(acc['round']==1)
    acc['retained']=(acc.final>0)&(acc['round']==1)
    gate=acc.groupby(['reader','start'])[['accepted','poor_mean','poor_worst','selected','retained']].sum().reset_index()
    cols=['method','utility','loss','calls','auroc','auprc','sensitivity','specificity','seed_sd']
    v=['start','method','round','status','reference','estimate','low','high','wins']
    neg=read('transfer').query(core+" and protocol=='sample' and status=='final'").groupby(['start','method']).agg(negative_centers=('negative','sum'),worst_delta=('delta','min'),worst_utility=('utility','min')).reset_index()
    cost=read('acceptance').query(core+" and arm in ['Full','FineTune']").groupby(['start','arm'])[['updates','branches','labels']].sum().reset_index()
    doc=f"""# 决策价值与保守递归更新

版本 `{rev}`。历史五中心探索性复用，935 人中 273 例阳性，三种子 17、29、43。以下是冻结策略的历史回放，不能证明临床干预效果。表中效用越大越好，首要终点为 R1、预算 4、允许 STOP 的中心等权效用。

{Path('decision_v3/findings.md').read_text() if out.name=='real01' else '本次独立运行结果见以下表格。'}

## 方向与曲率

源 train 的三折交叉拟合。每患者等权，患者内按状态及合法服务分配权重，各模态内归一化后对 15 组取均值。C 为方向纠正，K 为曲率，G=C−K−0.025。correct 表示 C>0，wrong 表示调用后错误类别概率超过 95%。同状态 HPV 相对可用阴道镜均值的净收益差为 {checks[checks.task.isin(base.task)].hpv_colpo.mean():.5f}。interactions.csv 是空状态下的二阶描述量。

{table(m)}

## 同状态排序与转移

相关系数与 Top1 排除 STOP，并列按分数并列集合分摊，相关系数不可定义的状态跳过，undefined 为相应诊断。regret 允许 STOP。实际访问分布见 solver.csv 的模态计数。M4 使用 Reader 概率，M5_noCK 切换到独立风险估计，M5 再加入积分分解监督。GH_error 比较 32 和 64 节点，MC_mae 使用 2048 次抽样。

{table(ranking)}

{table(t)}

## 允许停止

{table(a[cols])}

## 强制四次

{table(s[cols])}

## 预算特异训练

{table(read('budget').query("reader=='R1' and aggregation=='macro' and protocol=='stop' and method in ['M1','M2','M5','BestStatic','Fixed','Clinical_Only']").pivot(index='budget',columns='method',values='utility').reset_index())}

## 主要配对效用差与各中心方向

先在同一患者内平均三种子的效用，再对中心等权。loss 是平均加权损失，ensemble_loss 对平均概率算加权损失，AUROC 和 AUPRC 使用平均概率。按中心和类别分层配对重采患者 2000 次，百分位区间只反映给定中心下患者抽样不确定性。六项主比较用 Holm 校正，区间为边际 95% 区间。其余比较均为探索性。

{table(p[p.primary][v+['holm']+sites])}

## 消融及配对对照

{table(p[(~p.primary)&(p.protocol!='strict')][v])}

## RSI

主分析按概率策略每人四次共用随机数回放。策略起点为含 STOP 的 softmax，数值与贪心规划有别。普通微调和 Full 每轮同为 12 步，共六轮。首轮候选逐分支相同输入的比较见上表 candidate，后续随策略分化，实际分支数见 acceptance.csv。Long 使用交叉拟合终局优势。Full 以中心分歧及患者重采样误差各乘 0.5 作启发式惩罚，KL 上限 0.08。JointWM 另更新转移模型。原算法的 PPO World 兼容对照单列。

{table(final[['start']+cols+['regret']])}

{table(b.query("start=='PPO_World' and round in [0,6]")[['round']+cols])}

每行 90 轮，poor_mean 和 poor_worst 分别为均值未改善、最差中心下降超过 0.02 的次数，可重叠。selected 与 retained 为 15 个任务中有候选入选及终审后保留的数量。verify 多轮复用，仅对每臂锁定的候选用 confirm 一次，配对下界不大于零即回滚。selected 包含无候选时的 Frozen。逐轮见 rsi_rounds.csv，逐中心负迁移见 transfer.csv。

{table(gate)}

{table(neg)}

{table(cost)}

{table(b.query("method=='Full' and protocol=='sample' and status in ['candidate','deployed','selected','final']")[['start','round','status','utility','calls','regret']])}

## R2 复核

{table(read('paired_differences').query("reader=='R2' and metric=='utility' and status=='final'")[['start','method','reference','estimate','low','high']+sites])}


{table(read('solver').query("reader=='R2' and aggregation=='macro' and protocol=='stop'")[cols])}

{table(read('rsi_rounds').query("reader=='R2' and aggregation=='macro' and protocol=='sample' and (method=='Frozen' or status=='final')")[['start']+cols])}
"""
    (out/'FINAL_REPORT.md').write_text(doc)
    rec=read('reader_check')
    from .data import load
    roles=[]
    for r in base.itertuples():
        c,s,d=load(r.site,r.seed)
        ref=rec[(rec.center==r.site)&(rec.seed==r.seed)].iloc[0]
        assert file_sha256(d/'R1_1.joblib')==ref.reader_hash
        assert hashlib.sha256(json.dumps({k:x.tolist() for k,x in s.items()}).encode()).hexdigest()==ref.split_hash
        roles.append(dict(center=r.site,seed=r.seed,**{k:len(v) for k,v in s.items()}))
    pd.DataFrame(roles).to_csv(out/'partitions.csv',index=False)
    assert len(rec)==60 and rec.max_error.max()<1e-8
    assert len(p[p.primary])==6 and np.isfinite(p[['estimate','low','high']]).all().all()
    (out/'AUDIT.md').write_text(f"""# V3 完整性审计

通过 90 个调度任务及 {checks.methods.sum()} 个方法项核对。最终失败 0，阻塞 0。实际发生重试的任务数为 {(status.attempt>1).sum()}。原始日志和隔离输出仅保存在本机。预算 1 探针曾构造已用完预算的状态，已限制到有效深度。R2 首两任务检查器曾混用缓存与不同推理批量，同输入可复现微小舍入差。现清空两侧缓存，要求同批量扰动后逐项相等。两项修复均未改变方法和选模规则。

{table(rec.query("seed==17 and policy=='initial_only'")[['center','n','positive','hpv','tct','both']])}

复核 935 个不同索引，273 阳性，506 双临床可用。均有 12 个 OCT 点位代表帧及 3 个阴道镜槽，另 3 个旧槽始终屏蔽。没有重新审阅原图、跨院同人异号及临床时间戳。HPV、TCT 有独立服务列。R1 为 877 维普通 BCE 正则 LR，C=0.001，未校准。V2 四种查询方式预测最大误差 {rec.max_error.max():.3g}。下表为未校准的中心等权普通对数损失。

{table(rec.groupby('policy').loss.mean().reset_index())}

数据、划分、Reader、锁定代码与依赖哈希通过。train 内三折 OOF，discover 早停，verify 选静态方案和轮次，confirm 终审，cal 用固定顺序确定目标特异度 75% 的共享阈值。V2 未找到可直接复用的同口径阈值。test 只在每项冻结后评分。历史留出中心已有探索，不能当作独立确证。未读证据与标签扰动是抽查，另对轨迹全量核对合法性。

{checks.rows.sum()} 条评价记录，含多种子和重复策略。{checks.trajectory_files.sum()} 个已存动作文件，{checks.trajectories.sum()} 条轨迹，缓存复用及预算外 All 不重复存轨迹。逐文件检查测试患者集合、合法性、重复查询、STOP、严格预算和费用。人工抽查 M5 的一个四步序列，第 4 个 OCT 点位、第二阴道镜槽、HPV、第一阴道镜槽，成本 0.100，无重读。分解最大绝对误差 {checks.identity_error.max():.3g}，最小 K 为 {checks.minK.min():.3g}。六轮快照、保守门槛、拒绝后概率及效用回退核对通过。30 组 Full 与 FineTune 首轮回放逐数组相同。costs.csv 的 CUDA 计时包含等待，不能解释为独占 GPU 时间。labels 按状态计，patients 表示患者数。

没有找到原始 TSC_V3.zip 及配套参考源码。本地依据粘贴任务书独立实现数学模块与测试，未运行原包测试。已有 16 项、V2 的 3 项和 V3 的 7 项测试通过。归档仅允许汇总表、文档与图。细粒度机制分层仅留本机，压缩包只含按模态汇总的机制行。原始环境清单留本机，包内精简硬件和路径信息。
""")
    (out/'REPRODUCE.md').write_text(f"""# 本机复现

代码 {rev}，分支 experiment/decision-world-v3。依赖本机 V2 特征、分折、Reader 与 .cuda 环境。训练时哈希见 RUN_MANIFEST.json。已有任务中断时在工作树执行 source v3.env 后运行 python -m decision_v3.cli resume。单任务可对 pending 项使用 python -m decision_v3.cli single 0 "$task"。重建审计及报告只需下列第一、二行和最后一行。新实验需独立输出目录，结论段为 real01 人工撰写，仅适用于该批次。

```bash
cd /data2/hmy_pri/RSI_L_TSC_v3
source v3.env
export OUT="$ORIG/results/decision_world_v3/repro_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"/{{logs,figures,private}}
python -m unittest discover -s tests
python -m unittest decision_v2.test_readers decision_v3.test_decision_math decision_v3.test_pipeline
python -c 'from decision_v3.data import checks; checks()'
python -m decision_v3.cli plan
CUDA_VISIBLE_DEVICES=0 python -m decision_v3.cli smoke
python -m decision_v3.cli run
python -m decision_v3.cli report
```
""")
    pack=out/'decision_world_v3_aggregate.zip'
    names='TASK_STATUS METHOD_PLAN method_status mechanism reader_check action_ranking solver planning budget rsi_rounds acceptance paired_differences costs by_center seed_metrics intervals transfer transition interactions integrity partitions matched_replay'.split()
    manifest=json.loads((out/'RUN_MANIFEST.json').read_text())
    manifest={k:manifest[k] for k in ['version','branch','config','dataset','python','cuda','torch','versions','code']}
    manifest['report_version']=rev
    with zipfile.ZipFile(pack,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('RUN_MANIFEST.json',json.dumps(manifest,indent=2))
        for k in names:
            df=read(k)
            assert len(df)>0 and not set(df.columns)&{'idx','patient','patient_id','actions','p_final','y','evidence'}
            if k=='mechanism':df=df[df.strata=='mod']
            if k=='interactions':df=df[df['size']>=10]
            z.writestr(k+'.csv',df.to_csv(index=False))
        for name in ('REPRODUCE.md','FINAL_REPORT.md','AUDIT.md'):
            import re
            z.writestr(name,re.sub('人工抽查 M5[^。]+。','去标识化个案序列仅见本机审计。',(out/name).read_text()))
        for ext in ['png','pdf']:
            images=list((out/'figures').glob('*.'+ext))
            assert len(images)==9
            for f in images:
                if ext=='png':Image.open(f).verify()
                else:assert f.read_bytes().startswith(b'%PDF')
                z.write(f,'figures/'+f.name)
    with zipfile.ZipFile(pack) as z:assert z.testzip() is None
    (out/'SHA256SUMS').write_text(''.join(file_sha256(f)+'  '+str(f.relative_to(out))+'\n' for f in sorted([*out.glob('*.*'),*out.glob('figures/*')]) if f.is_file()))
    print('verified',pack,file_sha256(pack))
if __name__=='__main__':deliver()
