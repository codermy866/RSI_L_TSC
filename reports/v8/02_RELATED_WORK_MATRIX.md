# 相关工作与技术边界

本次定向检索覆盖服务编排、主动信息获取、保守决策、稳健学习、优化和成像。按可核对的会议论文集、期刊、机构稿和作者代码库记录。表内年份为发表年份。相关性侧重候选与默认动作同时依赖一份观测这一问题。没有逐篇覆盖所有最新录用稿，没有将检索不到的实现当作不存在。未执行第三方仓库，也未向第三方提供本地数据。

## 相对选择与稳健性

|已发表工作|要解决的问题及反馈|目标、数学假设与结论边界|实现与可复用部分|
|---|---|---|---|
|Sawarni、Jin、Whitehouse、Syrgkanis，[Policy Learning with Abstention](https://proceedings.mlr.press/v300/sawarni26a.html)，AISTATS 2026|从历史处理和结果中学习何时暂缓行动。|将弃权收益设为随机选择价值加小额奖励，从近优策略分歧构造弃权类。在倾向得分等条件下给出遗憾结果。这里的默认动作有自己的条件收益，停止也另有含义。|作者实现未核实。可借鉴分歧区域和弃权收益对照。|
|Yamao、Kobayashi、Matsui、Nagai、Nishimura、Nakata，[Robust Decision-Focused Learning via Worst-Case Regret Minimization](https://proceedings.mlr.press/v337/yamao26a.html)，UAI 2026|目标系数含测量误差或部署分布发生变化。|对观测系数集合取最坏遗憾，或在条件经验分布附近作 Wasserstein 稳健优化。使用 Danskin 次梯度。与共享测量误差直接相邻，比较对象是情景下最优解，当前预检只比较指定动作对。|未核实代码。可核对不确定集和遗憾的定义。|
|Ben-Tal、Nemirovski，[Robust Convex Optimization](https://doi.org/10.1287/moor.23.4.769)，Mathematics of Operations Research 1998|已知集合中的参数不确定性。|椭球上线性函数的最坏偏移来自对偶范数。对差向量代入即可，保证只在指定集合中成立。|[作者稿](https://www2.isye.gatech.edu/~nemirovs/MOR_RCO_1998.pdf)可作公式核对，无须调用新学习器。|
|Si、Zhang、Zhou、Blanchet，[Distributionally Robust Policy Evaluation and Learning in Offline Contextual Bandits](https://proceedings.mlr.press/v119/si20a.html)，ICML 2020|只记录已分配行动的收益，部署总体可能偏移。|在分布邻域中求保守策略价值。需要可识别的历史行动机制和分布条件。有限窗口删除没有给出这种分布覆盖。|未核实代码。可借鉴离线评估假设清单。|
|Laroche、Trichelair、Tachet Des Combes，[Safe Policy Improvement with Baseline Bootstrapping](https://proceedings.mlr.press/v97/laroche19a.html)，ICML 2019|固定交互记录不足以支持任意新行动。|对证据不足部分保留基准行为。在论文的模型和样本条件下讨论安全改进。点位内帧数不等于独立访问次数。|[SPIBB](https://github.com/RomainLaroche/SPIBB)，可核查基准保留约束。|
|Franc、Prusa、Voracek，[Optimal Strategies for Reject Option Classifiers](https://www.jmlr.org/beta/papers/v24/21-0048.html)，JMLR 2023|分类置信与拒绝选项。|不同拒判准则涉及条件风险和选择覆盖，文中研究适当的不确定性排序。切换错误是相对损失，单次分类置信度只能作对照。|未核实实现。可复用覆盖率与风险分解。|
|Mandi、Bucarey、Mulamba Ke Tchomba、Guns，[Decision-Focused Learning: Through the Lens of Learning to Rank](https://proceedings.mlr.press/v162/mandi22a.html)，ICML 2022|按历史目标系数评价可行解。|将预测优化衔接到可行解排序，不要求绝对误差最小。预测排序保持并不保证真实排序正确。|[排序实现](https://github.com/JayMan91/ltr-predopt)，可对照成对损失。|
|He、Wang、Liu、Wang、Kong，[Learning Across the Gap: Hybrid Multi-armed Bandits with Heterogeneous Offline and Online Data](https://proceedings.neurips.cc/paper_files/paper/2025/hash/1d3d77002cdb7fc73fec66e4dd2d6dbe-Abstract-Conference.html)，NeurIPS 2025|离线偏好与在线奖励，或反向组合。|讨论不同反馈类型间的信息转移，在给定模型下给出遗憾界。这里重复删帧没有提供新的真实偏好或奖励。|未核实代码。可用于检查反馈权限。|

## 服务编排、信息价值与主动观测

|已发表工作|问题与反馈|目标、假设和局限|实现与可复用部分|
|---|---|---|---|
|Hashmi、Malik、Erradi、Rezgui，[QoS dependency modeling for composite systems](https://commons.emich.edu/fac_sch2018/89/)，IEEE TSC 2018|组合服务的质量指标相互依赖。|按调用结构建模质量依赖。建模相关性已有先例，依赖本身不保证改变最优服务。|未核实代码。复用依赖来源分类。|
|Liu、Sun、Wu、Aiello，[Cross-Chain Iot Service Composition: an Adaptive QoS Constraint-Based Approach](https://dblp.org/rec/conf/icws/LiuSWA25a)，ICWS 2025|跨链服务组合和自适应质量约束。|组织可行组合与质量限制，服务环境不同。仅核实题录和研究主题，不引用未核实的具体定理。|未核实代码。供服务身份与资源条件对照。|
|Kobayashi、Jing、Yao、Namkoong、Joshi，[Learning-To-Measure: In-Context Active Feature Acquisition](https://proceedings.mlr.press/v306/kobayashi26a.html)，ICML 2026|历史缺失与标签有限，依据已见特征选择测量。|以条件互信息驱动查询，结合跨任务不确定性估计。信息价值和相对默认的收费净收益需分别度量。|[Learning-To-Measure](https://github.com/reAIM-Lab/Learning-To-Measure)，可复核缺失掩码与获取准则。|
|Guney、Saichandran、Elzokm、Zhang、Kolachalama，[Active feature acquisition via explainability-driven ranking](https://proceedings.mlr.press/v267/guney25a.html)，ICML 2025|样本级观测预算与动态重要性。|根据解释信号排序特征，经验比较成本和任务表现。重要性不能替代错误切换的概率。|[作者仓库](https://github.com/vkola-lab/icml2025)，可对照按例排序。|
|Norcliffe、Lee、Imrie、Van Der Schaar、Lio，[Stochastic Encodings for Active Feature Acquisition](https://proceedings.mlr.press/v267/norcliffe25a.html)，ICML 2025|未见特征可能有多个实现。|在监督潜空间中推理可能的后续观测。未读特征的不确定性与已读证据的采样不确定性来源不同。|[SEFA](https://github.com/a-norcliffe/SEFA)，可核对随机编码和可见性约束。|
|Li、Oliva，[Active Feature Acquisition with Generative Surrogate Models](https://proceedings.mlr.press/v139/li21p.html)，ICML 2021|用条件生成分布评估下一次查询的信息增益。|学习输入依赖并提供中间奖励，依赖代理分布。不能从预期信息增益直接推导本任务的费用优势。|未核实代码。仅作信息价值定义比较。|
|Huang、Xu、Xie、Sugiyama、Niu、Chen，[Active Feature Acquisition with Supervised Matrix Completion](https://www.kdd.org/kdd2018/accepted-papers/view/active-feature-acquisition-with-supervised-matrix-completion)，KDD 2018|缺失矩阵上选择需获取的分量。|利用监督补全信号选择观测。回填的证据不能作为真实服务返回。|未核实代码。矩阵缺失问题的相邻对照。|

## 成像与不确定性测量

|已发表工作|反馈和研究目标|物理或统计假设与边界|代码与复用|
|---|---|---|---|
|Uribe-Patarroyo、Post、Ruiz-Lopera、Faber、Bouma，[Noise and bias in optical coherence tomography intensity signal decorrelation](https://pubmed.ncbi.nlm.nih.gov/34085035/)，OSA Continuum 2020|光学强度自相关的有限样本偏差及噪声。|涉及强度信号、统计偏差及噪声校正。冻结特征投影的 Pearson 相关不能直接继承其物理含义。|未核实代码。核对信号类型与采样条件。|
|Li 等，[Reliable Uncertainty Estimation via Discriminative Feature Learning for Evidential Deep Classification](https://pubmed.ncbi.nlm.nih.gov/42441467/)，IEEE TPAMI 2026|证据式分类与特征判别性。|在分类概率上构建高阶分布，研究分类不确定性。不同于同一观测引起的行动优势变化。|未核实代码。可作置信度与任务收益的边界参照。|

另见[补充矩阵](02_SUPPLEMENTARY_SOURCES.md)，涵盖 IEEE SCC、ICLR、AAAI、MICCAI 和 IEEE TMI 的六项工作。所有代码栏均为复用可能性，尚未在本项目运行或审查第三方许可兼容性。
