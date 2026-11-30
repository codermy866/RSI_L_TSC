# RSI_L_TSC 接续任务

先读 BENCHMARK.md。准备好真实特征后，先运行基准的 `--check-only`，再运行单留出中心的试跑。
1. 先按 README 跑模拟数据，核对病例分割、预算和退出动作，再看各方法是否生成了结果。
2. 在用户授权的真实数据目录内定位患者索引、OCT 点位、阴道镜视图和决策前临床信息。用现有编码器导出特征，按 README 的 JSONL 约定接入。记录队列匹配、患者级去重、各中心阳性数和缺失证据计数。
3. 只在源中心拟合特征转换、风险模型、PPO 和课程权重。开发集锁定阈值。留出中心只做最终评价。补查轨迹的病理与未调用证据只给训练评分端使用。
4. 先跑一个留出中心的固定顺序、普通强化学习和每轮纠错组。核对预测与轨迹，再跑完整对照和多种子。
5. 统一保留 PPO、风险模型和环境接口。做新方法时每次只修改一个问题，例如如何选错题。为它保留同预算的直接对照。模拟输出只作程序验证。

## Agent skills

### Issue tracker

Track issues in the project's local Markdown files. See `docs/agents/issue-tracker.md`.

### Triage labels

Use the five default labels. See `docs/agents/triage-labels.md`.

### Domain docs

Use the single-context layout. See `docs/agents/domain.md`.
