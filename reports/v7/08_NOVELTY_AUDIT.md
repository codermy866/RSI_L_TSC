# 独立审稿视角下的查新

按公开论文集条目核对以下七篇，链接为论文集原页。范围聚焦与服务选择最接近的统计问题，不能据此宣称穷尽所有服务编排工作。

| 研究 | 与本题重合的边界 |
|---|---|
| [Yang 等，UAI 2025](https://proceedings.mlr.press/v286/yang25b.html) | 有偏离线数据下辨识最佳动作。使用历史信息缩短探索已有直接先例。 |
| [Prevost 等，ACML 第 17 届](https://proceedings.mlr.press/v304/prevost26a.html) | 迁移环境下的问题依赖策略。不能将复用源均值本身当成新机制。 |
| [Deng 等，PMLR 275](https://proceedings.mlr.press/v275/deng25a.html) | 潜在上下文及协变量漂移中的可迁移性。病例重加权无法消除所有潜在混杂。 |
| [Komiyama 等，AISTATS 2026](https://proceedings.mlr.press/v300/komiyama26a.html) | 随时可停的最佳动作辨识与采样分配，须区分简单遗憾和探索期间累计代价。 |
| [Takemura，ICML 2023](https://proceedings.mlr.press/v202/takemura23a.html) | 保守上下文决策已有基线保护研究。仅凭平均转移收益无法证明安全。 |
| [Luo 等，COLT 2018](https://proceedings.mlr.press/v75/luo18a.html) | 非平稳上下文决策已有动态比较基准。院间差异也不能自动代表时间漂移。 |
| [Mandi 等，ICML 2022](https://proceedings.mlr.press/v162/mandi22a.html) | 面向决策的排序学习已有先例。应验证最佳动作和可实现价值是否改变。 |

无可靠漂移约束时，若只用目标观测构造上下界，且以上界低于另一动作下界为淘汰条件，就回到标准动作消除。若把源间隔直接当置信半径，则缺少误差覆盖依据。未通过现象关口，不提出新学习器，也没有独立的探索复杂度结果。
