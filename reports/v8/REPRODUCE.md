# V8 复现

依据基线 b7f93ee100df2e786d138f1eef7bb318753c1794 建立独立工作树。冻结提交为 c2b73bf3152063b299066b269c652ded4091905a。环境版本见 configs/v8/environment.json。需在原授权服务器上保留历史同级目录及既有 CUDA 环境，包含原始影像和本地标识映射、V1 划分、V2 冻结读出器、V4 扫描缓存、V5 预测、V6 A1 逐折参数和回放、V7 脱敏统计。Git 包不含这些私有输入。

在工作树根目录、两张卡可用时执行

```bash
bash scripts/run_v8.sh
source v8.env
python -m decision_v8.verify export
```

统一入口依次核验冻结摘要与源文件摘要、运行基准检查与 V8 单测、复核历史结果、审计逐帧映射，再以两张卡分别处理偶数和奇数任务。没有重新训练历史策略或视觉模型。影像像素审计读取全量文件，耗时较长。已生成的 scan.json 只对同一原始归档有效，若更换影像或历史配置，请使用独立新工作树和新的结果目录，不覆盖旧档。每折输出先写临时文件再更名。进程中断后再次运行可复用完整折。核验程序检查冻结动作、可见字段、离线结局、排序扰动和聚合一致性。

## 输出说明

- results/v8/logs 与 private 保留本机，含历史核验、运行、测试和内部状态。模型、患者记录、敏感路径和本机缓存摘要均不入发布包。
- coverage 和 checks 分别统计患者与状态。diagnostics 和 trends 只针对发生切换者，by_seed 按可用种子单列，故均值不必等于患者内合并后的主效应。by_center、contrasts 给出医院分解和同时校正的统计量。
- lag 描述 935 例的帧号间隔。rank_all 描述所有源验证状态，rank_paid_switch 为收费服务间切换的补充描述。两图位于 figures/v8，分别有 PDF、SVG 和 PNG。
- results/v8/v8_aggregate.zip 按清单收录报告、配置、脱敏统计和图片，含逐文件 SHA-256 摘要。reports/v8/tables 是当前快照的聚合副本。Git 分支只携带源码、配置、文字报告与脱敏表。
- 最高样本量与计数核对针对该冻结队列，输入不同不能沿用本次判定。当前数据不满足正式试验进入条件。

完整测试命令

```bash
source v8.env
python -m unittest discover -s tests
python -m unittest decision_v2.test_readers decision_v3.test_decision_math decision_v3.test_pipeline decision_v5.tests
for phase in v4 v6 v7 v8
do
    python -m unittest discover -s "tests/$phase"
done
```

本次格式整理并将价格改为读取同值冻结配置后，独立重新生成十五个诊断折，逐表、逐行比较与首轮相同。两次均复用同一份原图审计。历史 V6 测试路径读取 fit.json 时发出文件未显式关闭的 ResourceWarning，保留原版代码和警告。不存在因未获正向结果而改动假设、模型或阈值的轮次。
