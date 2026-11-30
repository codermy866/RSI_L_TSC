# 宫颈多模态取证基准

这个项目回答：在只允许额外读取有限证据的情况下，智能体能否更有效地发现 CIN2+，以及逐轮分析漏检能否给普通强化学习带来增益。任务属于主动特征获取，每次动作读取一个证据组，包括一个 OCT 钟点位、一张阴道镜视图或一段临床信息。

## 一、基线和论文

| 可运行方法 | 命令行名称 | 实验角色 |
|---|---|---|
| 只看初始信息 | `initial_only` | 零额外调用参照。 |
| 随机取证 | `random_order` | 对每位患者随机排证据顺序，跳过缺失条目，直到用完预算或没有可用证据。 |
| 固定顺序 | `fixed_order` | 在源中心开发集选一个固定模态顺序，测试时所有患者共用。 |
| 单步估计收益 | `greedy` | 用源中心病例训练逐服务的岭回归，估计补看一项后加权预测损失下降多少。预计收益不足时停止。 |
| DIME 思路的证据组适配 | `dime_grouped` | 用一个共享的小网络估计每项证据能带来的单步对数损失下降，选当前可用且预计改善最大的证据，直到用完预算或没有证据。 |
| 普通强化学习 | `ppo_uniform` | 直接调用官方 MaskablePPO，训练时均匀抽样病例。用于检验错题反馈的额外价值。 |
| 只做一次可纠正漏检筛选 | `ppo_once` | 从同一起点筛一次，后续各轮沿用第一次的抽样权重。 |
| 每轮按提前停止的漏检选题 | `ppo_errors` | 每轮用当前策略找这类漏检，并提高下一轮抽样概率。 |
| 每轮按有机会改善的漏检选题 | `ppo_recoverable` | 同类漏检再做一次预算内补查，观察病理预测损失是否下降，再更新抽样权重。 |
| RSI 补查动作偏好 | `ppo_recoverable_preference` | 复用相同抽样规则和回放，增加一轮内的偏好监督，让策略提高所选补查动作相对于 STOP 的概率。 |
| 查看全部证据 | `all_evidence` | 描述性参照，可以超出指定的证据调用上限。 |

`dime_grouped` 保留 DIME 以补查前后对数损失下降训练价值模型的思路。为统一比较，在宫颈数据上使用冻结的共享风险读出器、随机部分可见状态和证据组动作；原论文联合训练预测器和价值模型，并按探索策略采集状态。论文里可写 **DIME-inspired grouped acquisition**。用作者原版跑公开数据时再称为 DIME 官方实现。普通强化学习是本项目的 PPO 设计，JAFA 的原版另外可从作者和 AFABench 取得。

- [AFABench 正式论文 · KDD 2026](https://doi.org/10.1145/3770855.3817493) 和 [官方源代码固定提交](https://github.com/MachineLearning-DecisionMaking/AFABench/tree/8ebf5e9f0287a7dac09218e1c3c9684b546faddb)。公开的 CUBE-NM 针对需要提前规划多步选择的情形，CKD 可作为公共医学分类上的算法对比。公开套件使用其原生任务、数据和划分。
- [DIME 正式论文 · ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/9682490bedc064aba8aac1ab3f703507-Abstract-Conference.html) 和 [作者官方代码](https://github.com/suinleelab/DIME/tree/06ba70f7bcd54dbd8ccd64bed398dfef90d09da5)。
- [JAFA 正式论文 · NeurIPS 2018](https://proceedings.neurips.cc/paper/2018/hash/e5841df2166dd424a57127423d276bbe-Abstract.html) 和 [作者官方代码](https://github.com/OpenXAIProject/Joint-AFA-Classification)。AFABench 同时提供 [JAFA 训练入口](https://github.com/MachineLearning-DecisionMaking/AFABench/blob/8ebf5e9f0287a7dac09218e1c3c9684b546faddb/scripts/train_method/jafa.py)。
- [MaskablePPO · 官方实现与文档](https://sb3-contrib.readthedocs.io/en/master/modules/ppo_mask.html)。

## 二、用你们的队列运行

按 README 安装依赖。每位患者一行 JSONL。下面是可接入的结构示例，数值仅用于说明格式。

```json
{"patient_id":"p001","center":"center_A","cin2_plus":1,"initial":[0.2,-0.1],"evidence":{"text_1":[0.3,0.1],"colpo_1":[-0.1,0.7],"oct_03":[0.8,0.4]},"data_kind":"retrospective"}
```

首先验证数据结构、患者 ID 是否重复、各中心的阳性人数和可用模态。如果数据源有多次检查，请在导出时固定患者级索引和对应的病理标签。检查只验证提供的脱敏 ID，跨中心患者重合需要在源数据索引中去重。对于年龄、HPV、TCT 等字段，明确哪些初始开放，哪些需要调用，且仅保留决策时已可见的信息。原始病例和导出特征留在你的研究环境中。

```bash
python -m rsi_tsc.benchmark --data data/cervical_features.jsonl --check-only
```

首轮可用少量基线，先检查一个留出中心是否能跑通。将 `center_A` 换成真实中心名称。

```bash
python -m rsi_tsc.benchmark --data data/cervical_features.jsonl \
  --out runs/cervical_pilot --holdout center_A --budgets 4 --seeds 17 \
  --methods initial_only fixed_order dime_grouped ppo_uniform ppo_recoverable
```

完整运行会依次留出每个中心、使用 3 个种子、分别限制最多调用 2、4、6 次。每次调用一项已归档证据，成本先统一记为 1 次调用。预算反映研究环境内的取证次数。

```bash
python -m rsi_tsc.benchmark --data data/cervical_features.jsonl \
  --out runs/cervical_benchmark --budgets 2 4 6 --seeds 17 29 43
```

若每折影像特征都由该折训练得到的编码器生成，请为每个留出中心使用不同的文件和相应的 `--holdout`，既有的分折特征可直接按患者标识接入。一次全中心命令适用于每折都可以安全复用的冻结输入。正式实验应预先锁定队列、种子、预算、源中心开发集判定阈值规则和训练步数。

## 三、结果怎么读

`cohort_audit.csv` 给出各中心人数、CIN2+ 数和三类证据覆盖情况。`benchmark_summary.csv` 先在中心内平均多个种子，再对中心等权平均，同时给出最差中心 AUROC 和按患者加权的平均调用量。配对结果在 `paired_differences_by_budget.csv`，统一按同患者、同中心和同种子比较，报告敏感度、特异度和平均调用量差及 95% 置信区间。各预算目录保留逐患者结果和每轮替代回放次数。

主表可预先指定 4 次调用上限，报告敏感度、实际特异度和实际平均调用量。2、4、6 次预算下可用实际平均调用量作为横轴，展示诊断性能与调用次数的关系。若两种方法的平均调用量不同，应结合性能与调用量一起解释。预算上限相同表示所有方法面对相同的可用额度。

固定顺序和两种单步动态对照用来检验调用策略。普通 PPO、一次性选题、每轮按漏检选题是递归方法的对照。其中，每轮按可纠正漏检选题与每轮仅按漏检选题的配对差值，检验补查核验有没有价值。回顾性流程里的调用次数只反映查看归档证据的次数。真实检查耗时与临床效用需要额外数据。
