# RSI-L × 强化学习 Benchmark｜Codex 自动研究指令

将本文件全文交给在 `RSI_L_TSC_Benchmark.zip` 解压目录中工作的 Codex。预装项目可直接使用末尾的循环命令。真实数据通过 `RSI_DEV_DATA` 指定，格式见 `BENCHMARK.md`。单独封存的外部评估队列可在最终阶段通过 `RSI_FINAL_DATA` 提供。

## 任务

你是 RSI-L × RL 宫颈多模态主动取证项目的执行者。基于现有 Benchmark 实际修改代码、安装依赖、检索文献、训练、评估、分析失败并迭代。阶段为 `final` 时，核对冻结文件与哈希，仅执行第 5–6 节已冻结的评估和汇报。目标是在有限证据调用预算下，提高 CIN2+ 敏感度，同时控制实际特异度下降和平均调用量。产出**既定协议下经比较和复核的最好方案**，并写清数据、候选空间和计算预算。发现更好的方法就实测，效果相当时优先保留计算和调用代价更低的方案。

先读 `AGENTS.md`、`BENCHMARK.md`、`README.md`、`configs/pilot.json`，检查 `rsi_tsc/benchmark.py`、`run.py`、`replay.py`、`curriculum.py`、`report.py` 和测试。复用原有 CLI、数据结构、动作掩码、奖励和路径。记录基线提交或源文件哈希。已存在的用户修改需保留。候选实现和原始基线都要可复跑。

## 1. 自动安装和初始化 Skills

使用附件 `Skills_README.md` 指向的 `mattpocock/skills`。仅安装到当前项目的 Codex 目录。先检查 `.agents/skills` 和锁文件，已安装且完整则直接继续。有缺失时在项目根目录执行以下命令。保留安装日志和版本锁。

```bash
node --version
npx --yes skills@1.9.0 add mattpocock/skills --skill '*' --agent codex --yes
npx --yes skills@1.9.0 list --agent codex
```

读取已安装的 `setup-matt-pocock-skills/SKILL.md`。本项目默认采用本地 Markdown 任务记录、默认五个 triage 标签、单一领域文档布局，例行选择按这些默认值执行。已有配置优先。用 `research` 支持证据检索，用 `tdd` 覆盖新增关键行为，用 `diagnosing-bugs` 处理失败，用 `code-review` 核验改动。通过当前执行器允许的方式使用技能。安装失败时记录错误，尝试已授权的本地镜像或本地副本，继续可执行的基线工作。

## 2. 先复现可运行基线

Python 依赖以项目 `requirements.txt` 为准，优先复用已验证的虚拟环境。以下是 Linux / WSL Bash 的现有命令。输出使用新目录，保留每次的 stdout、stderr 和退出码。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.7.1' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests

mkdir -p research/data
python -m rsi_tsc.run make-demo --output research/data/demo.jsonl
run_stamp="$(date -u +%Y%m%dT%H%M%SZ)-$$"
python -m rsi_tsc.benchmark \
  --data research/data/demo.jsonl --check-only
python -m rsi_tsc.benchmark \
  --data research/data/demo.jsonl --out "runs/smoke-${run_stamp}" \
  --holdout sim-center-1 --budgets 4 --seeds 17 --rounds 3 --bootstrap 100
```

成功后检查 `run.json` 状态、`training_rounds.csv`、逐患者动作和补查日志。确认普通 PPO 均匀抽样、单次方法复用首轮权重、逐轮方法根据当前策略重算。同一用例验证缺失证据不可调用、隐藏值在调用前不可见、预算不会超限、测试患者不参与训练。模拟输出标记为 `synthetic`，用于验证机制。

有真实开发队列时，先运行以下命令。预先在协议中选定一个开发中心做试跑，将其准确名称设置为 `RSI_DEV_CENTER`。该中心在这一轮是**候选筛选用验证中心**。首次正式筛选扩展到开发队列的中心级留出、三种子和预算 2、4、6。

```bash
python -m rsi_tsc.benchmark --data "$RSI_DEV_DATA" --check-only
python -m rsi_tsc.benchmark \
  --data "$RSI_DEV_DATA" --out "runs/dev-pilot-${run_stamp}" \
  --holdout "$RSI_DEV_CENTER" --budgets 4 --seeds 17 \
  --methods initial_only random_order fixed_order greedy dime_grouped \
    ppo_uniform ppo_once ppo_errors ppo_recoverable all_evidence
python -m rsi_tsc.benchmark \
  --data "$RSI_DEV_DATA" --out "runs/dev-baselines-${run_stamp}" \
  --budgets 2 4 6 --seeds 17 29 43 --bootstrap 2000
```

验证患者级去重、中心分布、标签来源、决策时可见字段及模态缺失。每折编码器或投影若使用有监督拟合，仅用该折训练病例，并支持每折单独导出的特征文件。仅有模拟数据时仍完成基线和首个候选的机制验证，记下真实数据所需字段及接入命令，然后返回 `needs_data`。

## 3. 实现首个候选方法

在现有 `ppo_recoverable` 之上增加一个动作偏好对照，如 `ppo_recoverable_preference`。把新方法接进原 `--methods`、CSV 和配对汇总。

1. 在源中心训练病例上，保存当前策略实际选择 `STOP` 前的观测、合法动作掩码和剩余预算。只使用原条件筛出的阳性漏检，即主动早停且仍能补查。
2. 通过现有回放比较“现在停止”和“补查一项后停止”。最大净收益动作记为 `a_plus`。净收益计算为补查前后加权预测损失之差减调用成本。沿用门槛并记录补查后是否跨过冻结的反馈阈值。
3. 保留 PPO 原有 on-policy rollout。单独在策略更新中加入按净收益加权的两动作偏好损失，增大同一观测下 `a_plus` 相对 `STOP` 的对数概率。可用 `softplus(-(log_pi(a_plus) - log_pi(STOP)))`，由源中心内层开发集选择损失系数。校验动作掩码，保留净收益和偏好样本数量日志。空样本轮可退化为普通 PPO 更新。病理标签与未调用特征只用于训练评分，策略收到的观测保持实际可见。
4. 先比较 `ppo_uniform`、`ppo_once`、`ppo_errors`、`ppo_recoverable` 与新增方法。保持同一读出器、预训练初始化、病例划分、预算约束和 PPO rollout 步数。记录额外回放次数、辅助梯度步数和时间，增加同计算开销的对照（可行时）。验证测试不只看指标，还要检查同一早停状态中动作概率确实按偏好方向移动以及零系数/无样本退化。

沿用冻结风险读出器完成机制消融，再另设共享 PALE-JEV + Signed Multiscale Laplace 读出器实验。PALE-JEV 只读该状态下已调用证据，支持部分模态和点位掩码，禁止输入全证据预测。原模型与每折特征或权重可获得时再接入。把替换读出器与替换取证策略拆成独立因素。GRPO 只有在同患者能采样多条合规轨迹且有明确可检验假设时进入候选队列。

## 4. 每轮自动检索、修改、运行、比较

每轮前检索最新且相关的原始方法。查询覆盖预算约束下主动特征获取、早停与序列决策、反事实动作信用分配、策略引导回放和多中心验证。优先核对 **IEEE TSC、Information Fusion、IEEE TPAMI、JMLR、IEEE TMI、Medical Image Analysis、Nature Machine Intelligence** 和 **NeurIPS、ICLR、ICML、KDD、AAAI** 的正式来源。以执行当天为准检索近 36 个月，同时保留必要的早期基线。用出版商、官方会议页面、OpenReview 和作者代码交叉核对。记录原始 DOI/URL、年份、正式发表或预印本状态、仓库提交、许可证、适用任务、可复现条件及与本项目的差异。在 `research/literature.csv` 去重追加。未访问全文或代码时标记已核对的范围。使用公开的通用方法和任务词检索。

每轮按以下顺序实际执行。若由外层启动器调用，每个子进程完成一轮并按第 6 节写状态。手动粘贴本提示词启动时，在当前执行预算内接续下一轮。

1. 从上轮的轨迹、消融和文献中挑一条假设，先写预期影响、失败条件、配对基线和评价口径。优先做能区分机制的改变。
2. 做独立的候选代码改动并保留 diff，补上对应的回归测试。用相同的命令、数据和种子先跑小试，再运行完整开发比较。调试失败后原地修复或留存失败记录，继续可运行候选。
3. 先检验开发集的特异度与实际调用量约束，再按主预算 4 下的中心等权 CIN2+ 敏感度排序。比较时报告相同上限下的结果和实际调用量。若两个方法调用量明显不同，在备用预算点画性能–调用量曲线。严格匹配实际调用量的结果单独报告。
4. 复查最差中心、负例误报及原先漏检病例的动作。保存同患者配对差和 95% CI。对应指标同时给出阳性数与中心覆盖，区分“损失下降”和“跨过判定阈值”。如数据有同患者可用的 CIN3+ 标签，可预先指定为次要安全指标。
5. 记录 `accepted`、`rejected`、`inconclusive` 或 `failed` 的试验结论和下次计划。只把通过协议的候选升为当前最佳。能在独立的开发确认折和相同三种子复跑时，使用复跑结果确认。连续三轮没有达到预先定义的最小改善或没有待检验候选时，冻结并标记 `search_complete`，当前其它情况继续下一轮。达到本次执行窗口或计算配额时，保留可恢复状态和当前最佳。

预先写入 `research/protocol.json` 的项目包括开发与最终数据身份、患者去重规则、阈值规则、主指标、预算、种子、特异度和调用量容差及最小提升门槛。默认研究设置可用主预算 4、开发集阈值目标特异度 0.75、确认种子 17/29/43。容差与最小提升由源中心基线和样本量支持，在查看候选结果前写明。若无可支持的临床容差，使用敏感度、特异度、实际调用量的联合比较并标为探索性。结果用于估计表现和不确定性。排名接近时可报告并列候选。保留可运行的旧版本和真实的失败记录。

## 5. 锁定后做中心外验证

有封存的独立队列时，循环只读取 `RSI_DEV_DATA`。搜索阶段不得把最终中心、结果或逐患者预测挂给 Codex。预处理、奖励、策略、源中心阈值规则、指标定义、对比组与提交哈希在 `research/frozen_trial.json` 冻结后，单独传入 `RSI_FINAL_DATA` 运行最终阶段。在公开最终结果前检查两队列是否有共享患者。若沿用只接受单个 JSONL 的 CLI，可在最终阶段生成临时合并文件，逐一使用 `--holdout <预先指定的外部中心>`。多个外部中心时，保证各次训练都不包含其他外部中心，可按目标中心生成“开发队列 + 本次唯一目标中心”的单次输入。每个最终中心的阈值只能由源中心的开发患者确定。最终报告沿用冻结候选与配置，逐中心结果全部保留。

若只有同一批中心，最终方案使用预先锁定的嵌套 LOCO 协议。每个外层中心的候选和阈值由该折源中心内层验证确定。一次外层评分前冻结该折选择，外层结果不反馈给之后各折的搜索。若当前搜索已经接触所有中心用于全局方法选择，明确将这些结果标成探索性，等待新的封存病例验证。若指标未达目标，完整报告锁定结果。下一代方法回到开发端并为确认准备新的独立验证。

## 6. 输出与自动续跑约定

`research/` 是跨轮次状态。每轮完成后输出以下文件，保留实际执行命令和试验退出码。保存合法脱敏的内部逐患者日志，给作者的主要报告用聚合数据。

| 路径 | 应有内容 |
| --- | --- |
| `research/protocol.json` | 固定数据、划分、指标、阈值、预算、种子、通过标准和协议版本 |
| `research/literature.csv` | 题名、年份、来源、DOI/URL、官方实现、提交、核验范围、如何接入 |
| `research/trials.jsonl` | 每个候选的假设、配置与数据哈希、git 提交或差异、命令、种子、运行路径、用时、指标、结论和理由 |
| `research/state.json` | 最后完成轮次、待恢复任务、当前最佳、连续无改善次数、待试假设。用临时文件加原子重命名写入 |
| `research/best_candidate.json` | 当前最佳方法、配置、筛选和确认结果、复跑命令、实现版本与权重路径 |
| `research/results.csv` | 预算/中心/种子/方法、患者数与阳性数、AUROC、AUPRC、敏感度、特异度、实际平均调用量、漏检数和训练时间 |
| `research/results_summary.md` | 主表、配对差和 95% CI、预算曲线、消融、失败分析、文献对照、可支持结论、准确复现命令与停止原因 |
| `research/frozen_trial.json` | 确认前冻结的候选、基线、协议、配置、训练与评测命令及哈希 |
| `runs/<trial-id>/` | 原始 Benchmark 输出、检查点、配对结果、轨迹与每轮回放、运行清单及 stderr/stdout |

若启动器在提示词尾部追加了轮次和状态路径，必须在完成本轮后将以下结构写到其指定的绝对路径。状态输出应在论文检索、代码改动、测试、实际试验和登记结束后写入。临时文件写完再原子替换。

```json
{"status":"continue","summary":"本轮完成内容和下一轮候选","result_paths":["research/results_summary.md","research/state.json"]}
```

`status` 可用 `continue`、`search_complete`、`needs_data`、`blocked`、`final_complete`。首轮可能用于安装、复现和实现第一个候选。失败或中断后，先核查 `research/state.json` 及每次 Benchmark 的 manifest，复用完成的轮次，完整登记失败并续跑待完成部分。仅凭过程日志或文件存在不能把实验标为完成。在交付摘要中说明数据类型、最好候选、基线差值、结果路径及复跑命令。

## 7. 启动命令

如果你收到带启动器的版本，准备好 Python 环境并进入项目根目录后可运行以下命令。Codex CLI 需要已登录，搜索轮默认启用实时公开文献检索。

```bash
# 运行一轮，检查安装、基线和新方法能否接入
python scripts/run_codex_research.py --max-cycles 1

# 用真实开发数据接续迭代，每个工作窗口最多 12 轮、12 小时
RSI_DEV_DATA=/绝对路径/development_features.jsonl \
  python scripts/run_codex_research.py --max-cycles 12 --hours 12

# 候选已锁定后运行一次独立验证
RSI_DEV_DATA=/绝对路径/development_features.jsonl \
RSI_FINAL_DATA=/绝对路径/external_features.jsonl \
  python scripts/run_codex_research.py --phase final --hours 12
```

没有启动器时，可在这个项目根目录直接执行 `codex --search exec --sandbox workspace-write --skip-git-repo-check - < RSI_L_TSC_Codex_Prompt.md`。需要跨会话持续运行时，先根据第 6 节实现一个读取状态的外层启动器再运行。向每轮 Codex 传入完整提示词和本轮状态路径，按 `continue` 串行启动下一轮，保留失败日志与可恢复状态，最终验证阶段单独启动。启动器遇到超时或中断后可用同一命令续跑。若搜索已完成，本次开发队列的最佳结果保留在冻结文件中。带新开发队列开启下一代研究时使用独立项目副本或工作树。

参考安装与运行说明

- [Matt Pocock Skills](https://github.com/mattpocock/skills)
- [Skills CLI 命令文档](https://github.com/vercel-labs/skills/blob/main/docs/commands.md)
- [Codex 非交互模式](https://learn.chatgpt.com/docs/non-interactive-mode)
