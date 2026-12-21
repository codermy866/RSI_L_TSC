# 六视图 Solver 与离线工作流实验

在仓库根目录运行。依赖沿用 requirements.txt。旧的 benchmark 和
scripts/run_medicalrsi_harness.py 继续作为历史对照。新入口不读取旧的八视图检查点。
每次使用新输出目录，避免覆盖。所有数据、轨迹、权重和患者索引只留在本地 runs/。

## 1. 先验证 Solver

```bash
python -m unittest discover -s tests
python -m rsi_tsc.agent --demo --steps 128 --out runs/demo_solver
python -m rsi_tsc.agent --demo --steps 128 --rounds 2 --shift --out runs/demo_joint
```

模拟数据只验证程序。真实实验先检查数据，再做单折。以下假定文件为已脱敏的
JSONL，CENTER 已设为实际留出中心。源中心划分按患者分层，拆分前须跨中心去重。
各折特征只能由该折训练病例拟合或来自独立冻结的编码器。

```bash
DATA=data/cervical_features.jsonl
python -m rsi_tsc.agent --data "$DATA" --holdout "$CENTER" --check-only --out runs/check6
python -m rsi_tsc.agent --data "$DATA" --holdout "$CENTER" --steps 2048 --out runs/solver6
```

配置 configs/agent6.json 的动作顺序为 text_1 (HPV)、text_2 (TCT)、
colpo_1…6、oct_01…12、STOP。initial 可含年龄，不含已收费字段和病理。
每个 OCT 动作为一个已聚合点位。缺失键直接省略。原导出器可能产生第7、8视图，
加载时会拒绝未知键。先核实采集协议并按视图语义重新导出，禁止静默截断。
已有导出脚本部分队列会过滤无阴道镜病例，自然缺失实验需另行核对纳入名单。
--check-only 检查格式和划分，不能核实图像内容与患者匹配。

## 2. 再验证 Improver

```bash
python -m rsi_tsc.agent --data "$DATA" --holdout "$CENTER" --seed 17 --budget 4 \
  --steps 2048 --rounds 6 --shift --out runs/joint6
```

默认使用结构化排序器。它用独立验证收益与发现收益的历史平均差校正每条规则的排序。
可选安装与本地模型兼容的 transformers、peft、accelerate 后，追加
`--local-lm /path/to/local-causal-lm`。需要完整本地因果语言模型、独立数字 token、
q_proj/v_proj，单独的 MedicalRSI adapter 不够。输入仅为聚合收益和规则说明。
模型以数字 logits 排列十条候选规则，按验证集最优与最差候选的成对偏好更新 LoRA。
这是受限规则选择，不生成自由文本程序，也没有复现原论文的共享参数 GRPO。

### 数据与更新

* 每次只运行一个中心和种子。源中心预留 25% 校准，其余约 55/15/15/15 分给
  train、discover、verify、confirm。小样本无法支持时会报错。查看 protocol.json。
* train 拟合原有冻结读出器、PPO 与独立动作价值网络。按训练患者随机采样部分可见
  状态。单步目标是相对 STOP 的加权损失下降减成本，两步目标由冻结单步网络在第一次
  读取后决定是否再读一次。推理时将预测净收益加到 PPO 对数概率，STOP 偏置为零。
  两步目标可学习条件互补性，没有显式交互损失或全路径最优保证。
* discover 比较同病例替代轨迹。最后一步替换、倒数第二步改选后重新规划、
  主动停止后继续，分别限定到三种模态内得分最高的合法项。第十条规则提前结束最后一步。
  每条轨迹最多修改一次。verify 评价排名前 k 的有效候选，默认 k=3。
  每个源中心计算配对效用增量，评分为中心均值减 0.25 倍中心标准差。
  confirm 在无规则、旧规则和候选中选择最高分，零增益优先不使用规则。
  只保留一条规则。对发现集实际增益超过 0.02 的修改做一次加权动作偏好更新。
  确认分数针对更新前的 Solver，不能保证更新后仍有增益。两组验证患者跨轮复用，
  属于开发数据。cal 仅用基础 two 策略按目标特异度 75% 选一次共享分类阈值。
  测试中心仅报告结果，不应按其表现选择轮次或调参。

### 四个研究问题

|问题|比较方式|
|---|---|
|RQ1 效果与调用量|同折比较 random、fixed_order、greedy、dime、ppo、two 与预先指定的最后一轮 joint。独立训练预算 2/4/6 须分别运行 --budget。|
|RQ2 规划与停止|ppo、one、two、force 分别代表原始、单步、两步和强制继续到预算或无可用证据。|
|RQ3 递归改进|fixed 冻结改进算法但更新 Solver，improver 仅更新排序器，joint 联合更新。frozen_solver 将各轮选中的规则应用于初始策略，测量规则迁移，不能单独证明生成能力进步。|
|RQ4 迁移|--shift 在相同权重和阈值下额外测试屏蔽阴道镜与预算 2/6。人工屏蔽与自然缺失分开报告。|

正式实验按预先确定的中心、种子 17/29/43 循环。各方法保持编码器、患者、阈值和预算一致。
summary.csv 给出各折指标，traces.jsonl 含逐步合法分数、动作、风险、预算与退出原因。
evolution.json 记录排序、验证、确认、保留规则和参数更新状态。selected=null 表示未保留规则，
updated=false 表示 Solver 未做偏好更新。检查实际特异度、早停率、平均调用量，
并用患者级配对分析核对收益。调用次数只反映归档证据读取，不代表临床费用或实测服务时延。
