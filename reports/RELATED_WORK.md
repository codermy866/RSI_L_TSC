# 从计划成本到改变承诺的价值

[Agentic Services Computing](https://arxiv.org/abs/2509.24380) 的动态编排、服务组合与反思适应给出定位。这里的智能体维护预算、动作前提与未完成计划，服务返回改变后续决策。没有部署 LLM 或真实临床执行器。

最接近的是 [Zhang 等](https://arxiv.org/abs/2611.38568)。其 PushT 研究直接将信号触发与周期、等频随机、逐步调度打乱对照。V4 复用后两种实验设计，进一步问同一患者的两个已锁定后缀能否估计有符号的终点效用差。不能将等频控制本身作为贡献。[Honda 等](https://arxiv.org/abs/2304.12046) 已用强化学习决定是否重新生成导航路径。[BRACE](https://proceedings.mlr.press/v306/liu26fo.html) 联合决定是否重算、模式、上下文预算与延时目标。这里即使没有额外重算费，选择错误也能造成损失。[SDA-PLANNER](https://arxiv.org/abs/2509.26375) 以动作依赖图诊断并重构局部计划。档案证据查询不存在物理执行失败，调整的是仍然合法的后缀。

[Learning-to-Measure](https://arxiv.org/abs/2510.12624) 用不确定性及条件互信息构建跨任务的特征查询策略。已拥有的备选计划是本问题额外的比较对象。[自适应次模性](https://arxiv.org/abs/1003.3967) 的贪心保证依赖效用结构；固定风险模型的对数损失增量可以为负，无法直接套用。[SPO](https://arxiv.org/abs/1710.08005) 与[决策导向排序](https://arxiv.org/abs/2112.03609) 说明优化决策比统一预测精度更重要。本实验采用配对排序和加权损失作为对照，不声称复现其完整优化器。

[学习转交](https://proceedings.mlr.press/v119/mozannar20b.html) 对应继续执行或让替代决策者接管。[SPIBB](https://proceedings.mlr.press/v97/laroche19a.html) 在离线支持不足时约束策略偏离；本研究可枚举部分分支，但跨中心支持仍然有限。[Conformal Risk Control](https://arxiv.org/abs/2208.02814) 提供控制单调损失的框架。这里的患者最大残差阈值采用简单分割秩论证，没有复用其更一般的保证。

范围限于以上原始页面与公开摘要。预印本年份按首次公开计算。文献未证明该组合全球首创。没有将未经验证的作者代码或跨领域系统运行结果写入基线。
