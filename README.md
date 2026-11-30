# RSI_L_TSC

完整基准的运行命令、公开基线及主表读法见 [BENCHMARK.md](BENCHMARK.md)。
在已归档的宫颈病例上，比较不同的证据调用方法。智能体先看到一份简短的初始信息，再决定读一段文本、看一张阴道镜图、查一个 OCT 点位，或者停止并输出 CIN2+ 风险。所有方法使用相同的证据和风险模型。

递归改进的方法是每轮训练后回看误判。对于仍有预算就主动停止的阳性漏检，试着补查一项已归档证据。如果补查后的病理预测损失下降幅度超过调用成本和预设门槛，下一轮就增加该患者的训练抽样权重。策略更新后再用新策略回看、重新计算权重。这一版保留你们提出的整个反馈链，先研究“何时继续查”这一种失败。

官方 AFABench 的原始代码见 [upstream/AFABench](upstream/AFABench/README.md)，固定在提交 `8ebf5e9f0287a7dac09218e1c3c9684b546faddb`，按上游说明在独立环境运行。宫颈回放、分中心验证和 PPO 在本项目的 `rsi_tsc` 中实现，`dime_grouped` 是 DIME 的证据组适配。

使用 Git 克隆后，可运行 `git submodule update --init upstream/AFABench` 取回作者代码。编码器消融使用 `upstream/CLIP` 和 `upstream/DINOv2`，可按需用同一命令初始化。真实队列脚本依赖本地授权数据和历史目录结构。

## 1. 运行模拟实验

使用 Python 3.12。以下是 Linux CPU 命令。特征已提前计算时，当前实现使用 CPU 运行。
在 macOS 或 Windows 上，可以依照 PyTorch 的安装说明安装对应平台的 2.7.1，再安装 `requirements.txt`。

```bash
cd RSI_L_TSC
python -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.7.1' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python scripts/run_codex_research.py --max-cycles 1
```

未设置 `RSI_DEV_DATA` 时，启动器通过本地 Python 运行固定模拟实验。结果见 [research/results_summary.md](research/results_summary.md)，每轮原始输出和日志保存在 `runs/` 和 `research/agent_cycles/`。模拟病例的结果用来验证流水线，只标记为 `synthetic`。

## 2. 实验组

| 方法 | 命令行选项 | 怎么做 |
|---|---|---|
| 固定顺序 | `fixed_order` | 在开发集从六种模态顺序中选出最佳顺序。测试时按该顺序调用直到预算用完。 |
| 单步动态选证据 | `greedy` | 在源中心学习“现在多查一项预计有多少收益”，每步选择预计净收益最大的可用证据。 |
| 普通强化学习 | `ppo_uniform` | 用官方 MaskablePPO 学会选证据和停止。每轮均匀抽样训练病例。 |
| 只在开始时找一次错题 | `ppo_once` | 用初始策略检查哪些漏检可以补查改善，后续轮次持续使用第一次的权重。 |
| 每轮按漏检选题 | `ppo_errors` | 每轮提高“还有预算却提前停止的漏检”病例的权重。 |
| 每轮按可以改善的漏检选题 | `ppo_recoverable` | 在同类漏检中额外检查补查一项证据能否改善判断，再决定下一轮权重。 |
| 每轮按可以改善的漏检选题并监督补查动作 | `ppo_recoverable_preference` | 保留同样的病例抽样规则和 PPO rollout。在每轮更新后，用合法的补查动作与 STOP 做净收益加权的配对偏好更新。 |
| 全证据参照 | `all_evidence` | 直接读取全部可用证据，只作为完整输入的参照。 |

强化学习直接调用 [sb3-contrib MaskablePPO](https://sb3-contrib.readthedocs.io/en/master/modules/ppo_mask.html)。所有 PPO 组共享同一次预训练产生的起点、更新次数和奖励。评分使用病理标签对应的加权对数损失和调用成本。各组都按同一诊断规则和每病例分支上限做回放，课程只使用各自规定的信号。实际替代回放次数可能随策略的失败数不同，逐轮输出到 `probe_calls`。

偏好组每轮最多加一个梯度步。系数在 `configs/pilot.json` 中设置为 `preference_coefficient`，模拟用 1.0，零系数或无合格样本时保留 PPO 更新结果。真实数据的系数由源中心开发病例选择并在确认前冻结。训练日志记录样本数、平均净收益、耗时和更新前后的动作对数赔率。

重点比较每轮按可以改善的漏检选题，对普通强化学习、只查一次错题及只按误判选题分别有什么增益。将敏感度和特异度与实际调用次数一起解释。统一预算上限仍允许不同的实际调用量。以项目起步配置运行时，正式实验的步数、预算、阈值目标及对照方案需要通过源中心开发集预先确定。

## 3. 接入真实病例

每位患者一行 JSON，输入为现有图像或文本编码器产生的特征。项目从特征开始训练，不包含原始图像或文本编码器。请从现有服务器的数据索引导出下面的结构，按患者去重，并使用脱敏 ID。

```json
{"patient_id":"p001","center":"center_A","cin2_plus":1,"initial":[0.2,-0.1],"evidence":{"text_1":[0.3,0.1],"colpo_1":[-0.1,0.7],"oct_03":[0.8,0.4]},"data_kind":"retrospective"}
```

- `initial` 是决策时已可见的临床摘要特征。整份队列的初始向量长度一致。
- `evidence` 的键是证据条目，由 `configs/pilot.json` 指定。一个 OCT 钟点位可对应同点已归档帧的汇总特征。缺失条目直接省略。
- 导出后，各类证据向量需要使用同一长度。如果你们的特征维度不同，可用固定的补零映射。任何需要拟合的编码器、归一化或投影都只能使用该折的训练病例。如果每折特征由不同的模型生成，需每折单独导出文件并用相应的 `--holdout` 启动。单个文件一次跑全中心适用于无需在全队列拟合、且各折可共同使用的冻结特征。
- `cin2_plus` 只用于源中心训练奖励、失败诊断和最终评分。病理结论及其衍生字段不能进入特征。真实文本只能使用预设决策时点已可用的内容。
- CLI 预期各留出中心均有阳性和阴性，以便计算 AUROC。少数中心样本很少时，先核对分层后源中心训练和开发集的样本数量。

先跑一折，确认病例数、标签、缺失比例和调用轨迹，再扩展到全中心。下例中的中心名称需替换为实际数据中的名称。

```bash
python -m rsi_tsc.run run --data data/cervical_features.jsonl --out runs/real_pilot --holdout center_A
python -m rsi_tsc.run run --data data/cervical_features.jsonl --out runs/real_loco --seed 17 --seed 29 --seed 43
```

自动迭代使用已登录的 Codex CLI。给定开发特征后，设置单折试跑中心并运行搜索。冻结后再提供独立队列，用同一规则运行最终验证。

```bash
RSI_DEV_DATA=/absolute/development_features.jsonl RSI_DEV_CENTER=center_A \
  python scripts/run_codex_research.py --max-cycles 12 --hours 12

RSI_DEV_DATA=/absolute/development_features.jsonl RSI_FINAL_DATA=/absolute/external_features.jsonl \
  python scripts/run_codex_research.py --phase final --hours 12
```

默认每次调用计 1 个单位，主预算 4 次。可用 `--budget 2` 或 `--budget 6` 单独运行对应实验。当前实现衡量已归档证据的读取及分析次数，实际采集、转诊或检查时间需要额外数据支持。

### 本服务器的历史队列

五中心原始影像索引采用历史按中心划分。恩施、襄阳、武大人民医院用于开发阶段，荆州和十堰用于历史外部评估。双模态和三模态共享患者和切分。其余可无歧义匹配 OCT 的中心按同一个开发模型纳入双模态外部评估。年龄在初始状态开放，HPV 和 TCT 的临床文字字段作为可调用证据。原工作簿可回补无歧义匹配的临床字段。

用含 CUDA PyTorch 和对应 TorchVision 的 Python 运行 `scripts/export_cervical_evidence.py`。它从现有目录按 OCT 点位和阴道镜视图提取冻结 ConvNeXt-Tiny 特征。依次指定 `development`、`five-external`、`outside`，传入 ImageNet 权重 `convnext_tiny-983f1562.pth` 并输出至 `research/data/real`。在同一 Python 环境执行 `python -m scripts.reconcile_cervical_text development` 和 `python -m scripts.reconcile_cervical_text five-external` 以补齐文字字段。再执行 `python -m scripts.apply_cervical_pathology` 应用五中心病理终点。训练和报告使用项目虚拟环境。

```bash
source .venv/bin/activate
export RSI_RETRO_DATA_DIR=research/data/real/pathology
export RSI_RETRO_RESULTS_DIR=research/retrospective/pathology
export RSI_RETRO_RUN_DIR=runs/retrospective/pathology
python scripts/run_real_cohorts.py --phase development
python -m scripts.report_real_cohorts --freeze
python scripts/run_real_cohorts.py --phase external
python -m scripts.report_real_cohorts
```

`scripts.import_cervical_patch_cache` 可读取 1,897 次检查的历史特征缓存。每种影像模态算一次调用，源中心内按患者分组，重复检查归入同一集合。生成特征后，将上述三个环境变量的末级目录设为 `cached1897` 运行同一套训练和报告命令。该队列与点位级队列有重合。

各折运行目录在 `runs/retrospective`，协议和聚合结果在 `research/retrospective`。患者级分析文件与去标识化密钥留在项目本地。

## 4. 读结果

| 文件 | 内容 |
|---|---|
| `run.json` | 数据类型和哈希、依赖版本、配置、预算及任务完成状态。 |
| `predictions.csv` | 逐患者的风险、锁定阈值、判断、证据调用顺序和次数。 |
| `scores_by_center.csv` | 每个留出中心和种子的 AUROC、AUPRC、敏感度、特异度、漏检数及平均调用量。 |
| `paired_differences.csv` | 方法之间的敏感度、特异度及平均调用量差，按中心及标签分层，配对患者 bootstrap。多种子先在患者内平均。 |
| `training_rounds.csv` | 每轮检查了多少例、发现多少提前停止漏检、多少可能通过补查改善、额外尝试了多少次。 |
| `fold_XX/…` | 每折患者划分、风险模型、PPO 权重、每轮补查记录和本轮抽样权重。 |

“可以改善”按预设的净损失下降门槛定义。补查后越过固定判定阈值的病例单独统计。开头未观察的归档证据可以在调用后查看，原来就缺失的证据无法调用。当前实现按单个病例更新采样权重，按失败类型调整整个病例组和替换预算已耗尽的调用则属于后续实验。
