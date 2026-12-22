# 决策层世界模型实验

基于六视图分支 dab63c7。未传 --world 时保留原有策略。整个实验只读本机归档特征。
本分支没有生成影像，也不替换风险读出器。风险读出器在本折 train 拟合后冻结。
请同时参阅 AGENT.md 的数据约定和工作流规则表。

## 在双 A6000 上分阶段执行

在仓库根目录运行。复用支持 CUDA 的独立 Python 环境，核对 requirements.txt。
建议先运行 nvidia-smi 确认两卡可用。使用两个独立进程并行不同中心或种子。
每个进程只见一张卡。PPO、sklearn 与磁盘读取使用 CPU，概率网络和分支推演使用 GPU。
双卡不合并显存。模型很小，逐病例回放可能受 CPU 限制。仅使用已脱敏数据。
此工作树需通过绝对路径引用原服务器上的 JSONL。每行一位患者，initial 不含
HPV/TCT 和病理，text_1/2 为独立查询，oct_01…12、colpo_1…6 为证据键。
缺失就省略。先核实阴道镜采集语义，遇到第7、8视图不可直接截断。
以下脚本仅适用于各折可共用的冻结特征。若使用折特异编码器，分别传
python -m rsi_tsc.world_grid --centers 对应中心 --data 对应文件 --out 独立目录。

```bash
export DATA=/absolute/path/to/cervical_features.jsonl
export ROOT=runs/world_v1
export CENTER=实际留出中心名
export STEPS=2048 EPOCHS=30 ROUNDS=2
bash scripts/world_a6000.sh check
bash scripts/world_a6000.sh pilot
# 核对源中心开发报告，预先锁定训练步数、轮次与主比较
bash scripts/world_a6000.sh solver
bash scripts/world_a6000.sh budget
bash scripts/world_a6000.sh rsi
```

1. check 运行测试、CUDA 设备检查和所有中心 × 17/29/43 的拆分预检。患者级去重、
   编码器训练来源及临床时间点还需结合原始索引核对。输入文件与特征一旦变动使用新 ROOT。
2. pilot 仅用指定折内部的两颗种子 17/29。开发评价使用源中心 confirm，
   输出 stage=source_dev，不报告目标中心表现。检查每个 run 的 world_fit.json 中
   discovery_rmse 与 slot_mean_rmse，比较预测风险 logit 增量与各服务常数均值。
   coverage90 为校正前边际区间覆盖率。低误差不保证决策收益，结合 early_stop、
   utility、实际特异度与调用量判断是否出现恒停或用满预算。仅在源中心定参数。
   若为严格嵌套 LOCO，每折独立开发或预先固定所有超参数，不把某折的调参结果转给其他折。
3. solver 固定训练预算4。同一模型另测禁用阴道镜和预算2/6。budget 分别用2/6重新训练，
   与迁移测试分开。rsi 只在预算4比较固定规则排序、可学习排序和额外残差校正。
   默认结构化排序器，不调用外部服务或训练 LLM。要用 LoRA，单折 agent 入口另加 --local-lm。
4. 同样命令会按 DONE 跳过成功任务。中断的折重跑至新 run 目录，保留失败日志。
   不要对同一输出目录并发启动多个网格。修改版本、参数或数据后另设 ROOT。

## 假设和对照

状态由初始信息、可用/已读掩码、已读各项单独读取时的 logit 贡献与当前 logit 组成。
训练时从 train 采样部分可见集合，用共享读出器枚举合法的下一步。对每个动作联合预测
加入该证据的 logit 变化和其独立贡献，使用二元高斯负对数似然。
未观测证据与病理标签均不进入在线规划器。未在 train 见过的服务无世界模型加分。
纯规划器排除这些服务，混合策略保留 PPO 分数。

* wm_one 用 16 个 Sobol 样本计算 H(mean p) - mean H(p) 再扣调用成本。
  这是预测分歧的代理量，不能直接等同于真实条件互信息或病理损失下降。
* wm_two 在每个第一次模拟结果下重新选择最有价值的第二项或停止，取平均后加到第一步价值。
  禁止重复读取，预算仅剩一次时退化为 wm_one。wm_two_raw 不用源中心方差校正。
* ppo_world 将 wm_two 的净分数加入 PPO 对数概率，STOP 偏置为零。与 ppo、one、two、
  force、random、fixed_order、greedy、dime 在同一患者上比较。阈值统一由旧 two 在 cal 选择，
  75% 是校准目标，不保证测试达标。最终风险始终来自实际已读取的证据。
* joint_error 对比 joint。每轮从 discover 的真实读取结果计算分服务标准化预测残差，
  截断极值并向原尺度收缩，更新下一阶段的模拟方差，重新回放再做工作流选择与偏好学习。
  不重训世界模型主干。更新只使用源中心，预留 verify 排序、confirm 选择规则。
  各轮重复使用开发集。不可将改善直接归因于递归能力，需同时观察 fixed、improver、
  frozen_solver 和更新次数。joint_error 有额外回放，训练开销不等同。

## 核对输出

- grid.json 保存代码和输入散列。每折 protocol.json 存各划分索引。world.pt 与
  world_fit.json 保存模型、支持度与误差。evolution.json 记录逐轮修正尺度与规则接受情况。
- traces.jsonl 记录模拟风险均值、真实读取后的风险、残差与动作分数，仅保存在本地。
  summary.csv 为各折指标。utility 是负加权对数损失减实际调用成本。
- folds.csv、macro.csv 按种子和中心汇总，单类别中心保留可计算项并报告有效中心数。
  正式网格的 paired.csv 只比较原预算，按患者合并种子、在中心和类别内配对抽样 2000 次，
  报告敏感度、特异度与调用数差。区间不包含新中心抽样不确定性。模拟结果仅检查程序。
