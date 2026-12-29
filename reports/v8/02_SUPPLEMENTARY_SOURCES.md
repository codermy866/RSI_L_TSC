# 补充查新与复用边界

本表补充五个发表渠道。仅纳入能直接核对作者、题名与发表状态的相邻工作。年份按论文集或期刊卷期。检索侧重近两年，保留更贴近问题的早期工作。表中“未核实”仅描述核查进度，不能据此断言无代码。未运行第三方仓库。

| 已发表工作 | 对象、反馈与假设 | 目标、性质与 V8 的关系 | 代码与可复用范围 |
|---|---|---|---|
| Delgrange、Avalos、Röpke，[Deep SPI: Safe Policy Improvement via World Models](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0212b0dff7b4aa3bd8b8cc4ce24fd384-Abstract-Conference.html)，ICLR 2026 | 在线轨迹提供局部转移和奖励误差，需要对更新邻域施加约束。 | 研究何时允许策略更新。其单调改进与收敛结论依赖论文设定，不能从同一记录的重复删帧推出。 | [作者项目页](https://delgrange.me/project/deep_spi/)列出实现入口。仅作安全更新假设的比较，未引入额外训练。 |
| Peng、Garg、Kleinberg，[A No Free Lunch Theorem for Human-AI Collaboration](https://ojs.aaai.org/index.php/AAAI/article/download/33574/35729)，AAAI 2025 | 多个预测者给出分别校准的二分类概率，确定性规则结合这些概率。 | 研究组合能否普遍提升分类准确率。文中构造让非平凡组合退化的情形，说明个别预测校准不足以保证改选获益。其结论没有覆盖带调用成本的多服务效用。 | 本次未核实作者代码。可借鉴反例构造。 |
| Pugnana、Ruggieri，[A Model-Agnostic Heuristics for Selective Classification](https://ojs.aaai.org/index.php/AAAI/article/download/26133/25905)，AAAI 2023 | 用二分类器的折外置信度估计选择阈值。 | 通过分位数控制接收覆盖率。该思想可用于等切换率置信度对照。默认动作仍会产生收益或损失，拒判风险不能直接代替切换净效用。 | [SCross](https://github.com/andrepugni/SCross)，公开仓库标明 MIT，含交叉拟合实验。 |
| Linyuan Li 等，[CardioInterp: Generative Modeling for Cardiovascular OCT Interpolation with Anatomical Continuity and Fidelity](https://papers.miccai.org/miccai-2025/0129-Paper2405.html)，MICCAI 2025 | 心血管导管回撤导致切片间采样稀疏，已观测切片提供解剖上下文。 | 目标是合成中间切片，研究以插值保真度和结构连续性验证。当前宫颈数据缺少同样的回撤轨迹证据，不能据此换算物理间距，合成切片也不应计为实测反馈。 | [CardioInterp](https://github.com/Lee728243228/CardioInterp)，公开仓库标明 MIT，复用范围限于核对插值实验设计。 |
| Zhiwei Tan 等，[A Multi-Scale Fusion and Transformer Based Registration Guided Speckle Noise Reduction for OCT Images](https://pubmed.ncbi.nlm.nih.gov/37643098/)，IEEE TMI 43(1)，2024 | 视网膜多帧观测，先校正采集错位，再利用配准后的图像做平均。 | 比较配准精度与散斑抑制。图像错位可影响多帧比较，特征相关性本身不足以估计散斑去相关长度或切换错误率。 | 本次未核实作者代码。可复用配准条件检查思路。 |
| Alhosaini 等，[Caching Hierarchical Skylines for Efficient Service Composition on Service Graphs](https://doi.org/10.1109/SCC55611.2022.00015)，IEEE SCC 2022，[会议日程](https://conferences.computer.org/scc/2022/program/) | 多条执行路径构成服务图，给定服务质量属性，按需更新和复用候选集合。 | 以减少组合检索开销为目标，利用非支配关系筛选候选。其证据涉及服务组合效率，未给出受共同反馈影响的服务排序可靠性保证。 | [作者机构稿](https://opus.lib.uts.edu.au/bitstream/10453/157500/3/Caching_Hierarchical_Skylines_for_Efficient_Service_Composition_on_Service_Graphs.pdf)可核查算法描述，未核实代码。 |

检索覆盖以公开可访问材料为限，未完成对各会刊所有最新录用稿和全部补充材料的逐项审计。上述安全更新、拒判和采样研究分别处理不同层次的不确定性。将同一扰动施加于候选和默认动作时，应单独核对二者分数的共同变化、相对排序的变化以及相对实际净效用的预测误差。三个量不能相互替代。
